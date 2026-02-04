import numpy as np
import open3d as o3d
import cv2
import argparse
import plotly.graph_objects as go
from sklearn.neighbors import NearestNeighbors
import glob
import copy
import time
import math

intrinsic = np.array([[256,0,256],
                      [0,256,256],
                      [0,0,1]])
def depth_image_to_point_cloud(rgb, depth, intrinsic, depth_scale):
    height, width = depth.shape
    pcd = o3d.geometry.PointCloud()
    fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]

    # Create pixel grid
    grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
    grid_x = grid_x.astype(np.float32)
    grid_y = grid_y.astype(np.float32)

    z = depth / depth_scale
    x = (grid_x - cx) * z / fx
    y = (grid_y - cy) * z / fy

    # Reshape the coordinate arrays to a flat list of points
    points = np.column_stack((x.flatten(), y.flatten(), z.flatten()))

    # Reshape the RGB image to a flat list of colors
    colors = (rgb / 255.0).reshape(-1, 3)

    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    cam_pcd = o3d.geometry.PointCloud()
    cam_pcd.points.append([0,0,0])
    cam_pcd.colors.append([1,0,0]) 

    return pcd, cam_pcd

def preprocess_point_cloud(pcd, voxel_size):
    pcd_down = pcd.voxel_down_sample(voxel_size)
    radius_normal = voxel_size * 3
    pcd_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
    radius_feature = voxel_size * 7
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(pcd_down,
               o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))
    print("#---pcd_down:\n", pcd_down)

    return pcd_down, pcd_fpfh

def prepare_dataset(voxel_size, id, pcd_list):
    source = pcd_list[id+1]
    target = pcd_list[id]
    source_down, source_fpfh = preprocess_point_cloud(source, voxel_size)
    target_down, target_fpfh = preprocess_point_cloud(target, voxel_size)
    return source_down, target_down, source_fpfh, target_fpfh

def draw_registration_result(source, target, transformation, title='Title_draw_registration_result'):
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0.706, 0])
    target_temp.paint_uniform_color([0, 0.651, 0.929])
    source_temp.transform(transformation)
    o3d.visualization.draw_geometries([source_temp, target_temp], window_name=title)

def execute_global_registration(source_down, target_down, source_fpfh,
                                target_fpfh, voxel_size):
    distance_threshold = voxel_size * 1.25
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh, True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3, [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(
                0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                distance_threshold)
        ], o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))
    return result

def o3d_icp(source_down, target_down, trans_init, threshold):
    reg_p2p = o3d.pipelines.registration.registration_icp(
        source_down, target_down, threshold, trans_init.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPoint())
    return reg_p2p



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



def reconstruct(args): 
    # Get RGB image and depth path
    floor_data_root = args.data_root
    rgb_file_list = glob.glob(r'./rgb/*')
    depth_file_list = glob.glob(r'./depth/*')

    print("***-------------------------------")

    rgb_file_list = [f"{floor_data_root}/rgb/{i+1}.png" for i in range(188)]
    depth_file_list = [f"{floor_data_root}/depth/{i+1}.png" for i in range(188)]

    depth_scale = 50.0  
    pcd_list = []
    camera_pcd = []
    counts = 0
    estimate_camera_cloud = o3d.geometry.PointCloud()
    for i in range(1, 188):  
        counts += 1
        rgb = cv2.cvtColor(cv2.imread(rgb_file_list[i], 3), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(depth_file_list[i], -1)
        pcd ,cam_pcd= depth_image_to_point_cloud(rgb, depth, intrinsic, depth_scale)
        camera_pcd.append(cam_pcd)
        pcd_list.append(pcd)
        print("load image: ", counts)
    # print("PCD list: \n",pcd_list)
    result_list = []

    for i in range(len(pcd_list) - 1):
        print(f'processing point cloud {i+1} and {i+2}:')
        source_down, target_down, source_fpfh, target_fpfh = prepare_dataset(voxel_size, i, pcd_list)

        if i == 0:
            result_list.append(target_down)
        else: 
            pass

        result_ransac = execute_global_registration(source_down, result_list[i],
                                                   source_fpfh, target_fpfh,
                                                   voxel_size)
        
        #----ICP  o3d --------------#
        if args.version == 'o3d_icp':
            result = o3d_icp(source_down, result_list[i], result_ransac, threshold=0.02)
            result_list.append(source_down.transform(result.transformation))
            camera_pcd[i-1] = camera_pcd[i-1].transform(result.transformation)
        #----ICP--m----------------#
        elif args.version == 'my_icp':
            result = my_icp(source_down, result_list[i], result_ransac.transformation)  # result_ransac.transformation
            result_list.append(source_down.transform(result))
            camera_pcd[i-1] = camera_pcd[i-1].transform(result)
        #-----------------------------#



    for i, point_cloud in enumerate(result_list):
        xyz_points = np.asarray(point_cloud.points)
        colors = np.asarray(point_cloud.colors)
        if args.floor == 1:
            if args.version == 'o3d_icp':
                threshold_y = -0.10 # -0.20
            elif args.version == 'my_icp':
                threshold_y = -0.05 # -0.20
        elif args.floor == 2:
            if args.version == 'o3d_icp':
                threshold_y = -0.10 # -0.20
            elif args.version == 'my_icp':
                threshold_y = -0.05 # -0.20
        filtered_xyz_points = xyz_points[xyz_points[:, 1] >= threshold_y]
        filtered_colors = colors[xyz_points[:, 1] >= threshold_y]
        result_list[i].points = o3d.utility.Vector3dVector(filtered_xyz_points)
        result_list[i].colors = o3d.utility.Vector3dVector(filtered_colors)

        pointcloud = o3d.geometry.PointCloud()  # when using this threee, should [result_list] in o3d.visualization.draw_geometries
    for result in result_list:
        pointcloud += result    
    
    for pcd in camera_pcd:
        estimate_camera_cloud += pcd
    estimate_lines = []
    for i in range(len(estimate_camera_cloud.points) - 1):
        estimate_lines.append([i, i + 1])
    estimate_line_set = o3d.geometry.LineSet()
    estimate_line_set.points = o3d.utility.Vector3dVector(estimate_camera_cloud.points)
    estimate_line_set.lines = o3d.utility.Vector2iVector(estimate_lines)
    estimate_line_set.paint_uniform_color([1, 0, 0])
    gt_pose_cloud, gt_line_set = gt_pose_black_line(args)

    return pointcloud, gt_pose_cloud, gt_line_set, estimate_camera_cloud, estimate_line_set

def calculate_mean_l2_distance(gt_pos_pcd, estimate_camera_cloud):
    sum = 0
    for i in range(len(estimate_camera_cloud.points)):
        x = gt_pos_pcd.points[i][0]-estimate_camera_cloud.points[i][0]
        y = gt_pos_pcd.points[i][1]-estimate_camera_cloud.points[i][1]
        z = gt_pos_pcd.points[i][2]-estimate_camera_cloud.points[i][2]
        sum += math.sqrt(x**2 + y**2 + z**2)
    return sum/len(estimate_camera_cloud.points)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--floor', type=int, default=1)
    parser.add_argument('-v', '--version', type=str, default='o3d_icp', help='o3d_icp or my_icp')
    args = parser.parse_args()
    start_time = time.time()

    # accurate(0.025)will over 300 sec.  # fast(0.05)
    if args.floor == 1:
        args.data_root = "data_collection/first_floor/" 
        if args.version == 'o3d_icp':
            voxel_size =  0.027
        elif args.version == 'my_icp':
            voxel_size =  0.03
    elif args.floor == 2:
        args.data_root = "data_collection/second_floor/"
        if args.version == 'o3d_icp':
            voxel_size =  0.03
        elif args.version == 'my_icp':
            voxel_size =  0.026 #0.026

    result_list, gt_pose_cloud, gt_line_set, estimate_camera_cloud, estimate_line_set = reconstruct(args)  # result_pcd, pred_cam_pos = reconstruct()
    end_time = time.time()
    execution_time = end_time - start_time

    print("Execution time : ", execution_time, " seconds")
    '''
    Hint: Mean L2 distance = mean(norm(ground truth - estimated camera trajectory))
    '''
    print("Mean L2 distance:", calculate_mean_l2_distance(gt_pose_cloud, estimate_camera_cloud))

    #coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0]) # print the X Y Z axis (X:red  Y:green  Z:blue)

    o3d.visualization.draw_geometries([result_list, gt_line_set, estimate_line_set], window_name="Reconstructed Point Clouds")

