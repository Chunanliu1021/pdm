# pdm hw3
In this homework, we focus on how to navigate from point A to B using the RRT algorithm, doing it on first floor of apartment_0.

# 2D semantic map construction->get scatter graph
(1) Use semantic_3d_pointcloud (color01.npy & point.npy)
(2) Run draw_scatter.py (python draw_scatter.py)
(3) Get map.png


# RRT Algorithm
(1) Run rrt.py(should using arg like -> python rrt.py -t cooktop)
(2) The target:including rack, cushion, lamp, stair, and cooktop. 
(3) Double click to get 'start' point.

# Robot Navigation 
(1) Run python load_navigate.py -t cooktop.
(2) The target:including rack, cushion, lamp, stair, and cooktop. 
(3) The agent will navigate from the point you click to the target.
(4) The video will save in the video file.
