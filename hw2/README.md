# pdm-f23-hw2
Train a semantic segmentation model to predict
the labels of all objects in the environment, and reconstruct the 3D semantic
map of the apartment_0 environment.

## Task 1. Semantic Model Training 
### 1. Data Collection: 
(1) Use data_generator.py to collect data
(2) Customize dataset and create .odgt files for training.

### 2. Model Training: 
(1) Customize configuration file
(2) Model Training 
    python3 train.py --gpus 0 --cfg config/config.yaml
(3) run load.py to get depth and image, then make it to .odgt files
(4) Customize result1.yaml
(5) Evaluation of Semantic Segmentation Models 
    python3 eval_multipro.py --cfg ck_train_12/ade20k-hrnetv2-c1/result1.yaml --gpus 1

## Task 2. 3D Semantic Map Reconstruction:
(1) python 3d_semantic_map.py -f 1 -m 0
reconstruct  first floor and second floor (-f 1 or 2) and using model (-m 0 or 1)

