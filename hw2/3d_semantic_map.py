import numpy as np
import open3d as o3d
from sklearn.neighbors import NearestNeighbors
import argparse
import math
import glob
import time

star_time = time.time()
intrinsic = np.array([[256,0,256],
                      [0,256,256],
                      [0,0,1]])

def depth_image_to_point_cloud(rgb, depth, center=(256, 256), image_size=(512, 512), fov_deg=90):


    f = np.tan(np.deg2rad(fov_deg / 2)) * center[0]

    image = np.asarray(rgb)
    depth = np.asarray(depth)
    color = (image / 255).reshape(-1, 3)

    pixel_coords = np.indices(image_size).reshape(2, -1)
    d = depth.reshape(-1) / 1000  # Convert depth from millimeters to meters

    x = (center[0] - pixel_coords[1]) * d / f
    y = (center[1] - pixel_coords[0]) * d / f
    z = d

    xyz = np.vstack([x, y, z]).T

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(color)

    return pcd

def custom_voxel_downsample(input_point_cloud, voxel_size):
    points = np.asarray(input_point_cloud.points)
    colors = np.asarray(input_point_cloud.colors)

    voxel_indices = ((points / voxel_size) - (points.min(0) / voxel_size)).astype(int)

    # Create a dictionary to store the voxel points and colors
    voxel_data = {}

    for i in range(len(points)):
        voxel = tuple(voxel_indices[i])
        if voxel not in voxel_data:
            voxel_data[voxel] = {
                'points': [],
                'colors': []
            }
        voxel_data[voxel]['points'].append(tuple(points[i]))
        voxel_data[voxel]['colors'].append(tuple(colors[i]))

    downsampled_points = []
    downsampled_colors = []

    for voxel, data in voxel_data.items():
        points = data['points']
        colors = data['colors']
        
        # Calculate the mean of points and find the most frequent color
        mean_point = np.mean(points, axis=0)
        most_frequent_color = max(set(colors), key=colors.count)
        
        downsampled_points.append(mean_point)
        downsampled_colors.append(np.array(most_frequent_color))

    downsampled_point_cloud = o3d.geometry.PointCloud()
    downsampled_point_cloud.points = o3d.utility.Vector3dVector(downsampled_points)
    downsampled_point_cloud.colors = o3d.utility.Vector3dVector(downsampled_colors)

    return downsampled_point_cloud


def preprocess_point_cloud(pcd, voxel_size):

    pcd_down = pcd.voxel_down_sample(voxel_size=voxel_size)
    # pcd_down = custom_voxel_downsample(pcd, voxel_size=0.005)
    radius_normal = voxel_size * 2
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

    radius_feature = voxel_size * 5
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))

    return pcd_down, pcd_fpfh

def execute_global_registration(source_down, target_down, source_fpfh,
                                     target_fpfh, voxel_size):
    distance_threshold = voxel_size * 1.2
    result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh,
        o3d.pipelines.registration.FastGlobalRegistrationOption(
            maximum_correspondence_distance=distance_threshold))
    return result

def local_icp_algorithm(source_down, target_down, trans_init, voxel_size):
    distance_threshold = voxel_size * 1.5
    result = o3d.pipelines.registration.registration_icp(
        source_down, target_down, distance_threshold, trans_init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane())
    return result


def best_fit_transform(A, B):

    # Calculates the least-squares best-fit transform between corresponding 3D points source -> target
    assert np.shape(A) == np.shape(B)

    # number of dimensions
    m = np.shape(A)[1]

    # translate points to their centroids
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    AA = A - centroid_A
    BB = B - centroid_B

    # rotation matrix
    W = np.dot(BB.T, AA)
    U, S, VT = np.linalg.svd(W)
    R = np.dot(U, VT)

    # special reflection case
    if np.linalg.det(R) < 0:
        VT[m-1,:] *= -1
        R = np.dot(U, VT)

    # translation
    t = centroid_B.T - np.dot(R, centroid_A.T)

    # homogeneous transformation
    T = np.identity(m+1)
    T[:m, :m],T[:m, m] = R,t

    return T, R, t

def nearest_neighbor(src, dst):
    # assert src.shape == dst.shape
    neigh = NearestNeighbors(n_neighbors=1)
    neigh.fit(dst)
    distances, indices = neigh.kneighbors(src, return_distance=True)
    valid = distances < np.median(distances)*0.8
    return distances[valid].ravel(), indices[valid].ravel(),valid.ravel()

def my_icp(A, B, trans_init=None,  max_iterations=200000 ,tolerance=0.00001): 

    A = np.asarray(A.points)
    B = np.asarray(B.points)
    m = np.shape(A)[1]

    # make points homogeneous, copy them so as to maintain the originals
    src = np.ones((m+1,A.shape[0]))
    dst = np.ones((m+1,B.shape[0]))
    src[:m,:] = np.copy(A.T)
    dst[:m,:] = np.copy(B.T)

    # apply the initial pose estimation
    if trans_init is not None:
        src = np.dot(trans_init, src)
    prev_error = 0

    # main part
    for i in range(max_iterations):
        # find the nearest neighbours between the current source and destination points
        distances, indices, valid = nearest_neighbor(src[0:m,:].T, dst[0:m,:].T)

        # compute the transformation between the current source and nearest destination points
        T,_,_ = best_fit_transform(src[0:m,valid].T, dst[0:m,indices].T)
        
        # update the current source
        src = np.dot(T, src)

        # check error
        mean_error = np.mean(distances)
        if abs(prev_error-mean_error) < tolerance:
            break
        prev_error = mean_error

    # calculcate final tranformation
    T,_,_ = best_fit_transform(A, src[0:m,:].T)

    return T 

def gt_pose_black_line(args):
    file_path = args.data_root + "/GT_pose.npy"
    poses = np.load(file_path) 
    if args.floor == 1 :
        x = poses[:, 0]/1.95 -0.05 #-0.2
        y = poses[:, 1] -0.1 # -0.13
        z = -poses[:, 2]/1.95 -0.2# -0.1
    elif args.floor == 2:
        x = poses[:, 0]/2  +0.45# +0.2
        y = poses[:, 1] -3
        z = -poses[:, 2]/2  -0.4# -0.65

    xyz_points = np.vstack([x,y,z]).T

    gt_pose_pcd = o3d.geometry.PointCloud()
    gt_pose_pcd.points = o3d.utility.Vector3dVector(xyz_points)
    gt_pose_pcd.paint_uniform_color([0,0,0])

    gt_lines = []
    for i in range(len(xyz_points) - 1):
        gt_lines.append([i, i + 1])

    gt_line_set = o3d.geometry.LineSet()
    gt_line_set.points = o3d.utility.Vector3dVector(xyz_points)
    gt_line_set.lines = o3d.utility.Vector2iVector(gt_lines)

    return gt_pose_pcd, gt_line_set

def calculate_mean_l2_distance(gt_pos_pcd, estimate_camera_cloud):
    sum = 0
    for i in range(len(estimate_camera_cloud.points)):
        x = gt_pos_pcd.points[i][0]-estimate_camera_cloud.points[i][0]
        y = gt_pos_pcd.points[i][1]-estimate_camera_cloud.points[i][1]
        z = gt_pos_pcd.points[i][2]-estimate_camera_cloud.points[i][2]
        sum += math.sqrt(x**2 + y**2 + z**2)
    return sum/len(estimate_camera_cloud.points)

def reconstruct(args):

    voxel_size = 0.0025
    point_cloud = o3d.geometry.PointCloud()
    file_list = glob.glob("%s./semantic/*" % (args.data_root))
    # print("images total numbers : %d" % (len(file_list)))

    pcd = []
    pcd_down = []
    source_list = []

    fpfh = []
    for i in range(1, len(file_list)+1):
        if i == 1:
            # target point cloud
            rgb_image = o3d.io.read_image(
                "%s/semantic/%s.png" % (args.data_root, i))
            depth_image = o3d.io.read_image(
                "%s/depth/%s.png" % (args.data_root, i))
            print("Images: %d." % i)
            pcd.append(depth_image_to_point_cloud(rgb_image, depth_image))
            pcd_down.append(preprocess_point_cloud(
                pcd[i-1], voxel_size)[0])
            fpfh.append(preprocess_point_cloud(
                pcd[i-1], voxel_size)[1])
            source_list.append(pcd_down[i-1])
        else:
            # get source point cloud
            rgb_image = o3d.io.read_image(
                "%s/semantic/%s.png" % (args.data_root, i))
            depth_image = o3d.io.read_image(
                "%s/depth/%s.png" % (args.data_root, i))
            print("= ------------------------------------")
            print("dealing with picture %d..." % i)
            pcd.append(depth_image_to_point_cloud(rgb_image, depth_image))
            pcd_down.append(preprocess_point_cloud(
                pcd[i-1], voxel_size)[0])
            fpfh.append(preprocess_point_cloud(
                pcd[i-1], voxel_size)[1])

            # Global registeration
            result_ransac = execute_global_registration(pcd_down[i-1], source_list[i-2],
                                                             fpfh[i-1], fpfh[i-2], voxel_size)
            # ICP
            print("finish globle_registand doing ICP")

            trans = local_icp_algorithm(pcd_down[i-1], source_list[i-2],
                                            result_ransac.transformation, voxel_size)
            transformation = trans.transformation
            # transformation = result_ransac.transformation

            source_list.append(pcd_down[i-1].transform(transformation))

    for pcd in source_list:
        point_cloud += pcd

    xyz = np.asarray(point_cloud.points)
    colors = np.asarray(point_cloud.colors)
    if args.floor == 1:
        threshold_y = 0.0135
    elif args.floor == 2:
        threshold_y = 0.0115
    filtered_xyz = xyz[xyz[:, 1] <= threshold_y]
    filtered_colors = colors[xyz[:, 1] <= threshold_y]
    point_cloud.points = o3d.utility.Vector3dVector(filtered_xyz)
    point_cloud.colors = o3d.utility.Vector3dVector(filtered_colors)
    point_cloud = custom_voxel_downsample(point_cloud,voxel_size)
    return point_cloud

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--floor', type=int, default=1)
    parser.add_argument('--data_root', type=str, default='/first_floor')
    parser.add_argument('-m','--model',type=int, default=0)
    args = parser.parse_args()
    if args.model == 0:
        if args.floor == 1:
            args.data_root = "data_collection0/first_floor/"
        elif args.floor == 2:
            args.data_root = "data_collection0/second_floor/"
    elif args.model == 1:
        if args.floor == 1:
            args.data_root = "data_collection1/first_floor/"
        elif args.floor == 2:
            args.data_root = "data_collection1/second_floor/"
    
    result_pcd = reconstruct(args)

    end_time = time.time()
    execute_time = end_time - star_time
    print("execution time: ",execute_time," sec")
    o3d.visualization.draw_geometries([result_pcd])