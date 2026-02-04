# pdm-f23-hw1

conda activate habitat
cd to the data direction

## BEV projection
(1) python bev.py
(2) click the points on the window
(3) press any key to close the window and you will get the result image


## 3D Reconstruction
(1) run load.py to collect the data of first floor and second floor
(2) python reconstruct.py -f 1 -v o3d_icp
(using o3d icp to reconstruct the first floor)
