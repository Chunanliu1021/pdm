import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

point_path = "semantic_3d_pointcloud/point.npy"
color_path = "semantic_3d_pointcloud/color01.npy"

points = np.load(point_path)
colors = np.load(color_path)

pcd = o3d.geometry.PointCloud()
points = points * 10000 / 255
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(colors)

# filter the ceiling and the floor
xyz_points = np.asarray(pcd.points)
colors = np.asarray(pcd.colors)
ceiling_y = 0.013
floor_y = -1.35
filtered_xyz_points = xyz_points[(xyz_points[:, 1] <= ceiling_y)&(floor_y <= xyz_points[:, 1])]
filtered_colors = colors[(xyz_points[:, 1] <= ceiling_y)&(floor_y <= xyz_points[:, 1])]

pcd.points = o3d.utility.Vector3dVector(filtered_xyz_points)
pcd.colors = o3d.utility.Vector3dVector(filtered_colors)
# o3d.visualization.draw_geometries([pcd])
    
# create scatter plot
pixel_unit = 1/plt.rcParams['figure.dpi']
plt.figure(figsize=(1700 * pixel_unit, 1100 * pixel_unit))

points = np.asarray(pcd.points)
plt.scatter(points[:, 2], points[:, 0], s=5, c=np.asarray(pcd.colors), marker='o')

# Set the scale
plt.xlim(points[:, 2].min(), points[:, 2].max())
plt.ylim(points[:, 0].min(), points[:, 0].max())
plt.axis('off')
plt.savefig('map.png', bbox_inches='tight', pad_inches=0)

plt.show()
#----------------------
# Set color to black for all points
plt.scatter(points[:, 2], points[:, 0], s=5, c='black', marker='o')

# Set the scale
plt.xlim(points[:, 2].min(), points[:, 2].max())
plt.ylim(points[:, 0].min(), points[:, 0].max())
plt.axis('off')

# Save the image
plt.savefig('black_points_map.png', bbox_inches='tight', pad_inches=0)

# Display the plot
plt.show()