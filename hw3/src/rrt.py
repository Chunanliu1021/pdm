import numpy as np
import argparse
import os
import random
import math
import cv2

class Nodes:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.x_parent = []
        self.y_parent = []

class RRT:
    def __init__(self, map, offset, iteration):
        # create black obstacle map
        img = cv2.imread(map, cv2.IMREAD_GRAYSCALE) 
        img[np.where((img[:,:] != 255))] = 0
        dilation = cv2.erode(img, np.ones((3,3), np.uint8), iterations=12)
        self.dilation = dilation 
        self.map = cv2.imread(map) 
        self.iteration = iteration
        self.start = [0, 0]
        self.goal = [0, 0]
        self.offset = offset
        self.start_nodes = [()]
        self.target = " "

    def collision(self, x1, y1, x2, y2, img):
        # Check for collision between two points in the imageS
        if int(x1) == int(x2) and int(y1) == int(y2):
            print("No collision")
            return False

        num_points = 100
        x_values = np.linspace(x1, x2, num=num_points).astype(int)
        y_values = np.linspace(y1, y2, num=num_points).astype(int)

        colors = img[y_values, x_values]

        if 0 in colors:
            return True  # Collision
        else:
            return False 

    def dist_and_angle(self, x1, y1, x2, y2):
        # Calculate distance and angle between two points
        dist = math.sqrt(((x1 - x2) ** 2) + ((y1 - y2) ** 2))
        angle = math.atan2(y2 - y1, x2 - x1)
        return dist, angle

    def nearest_node(self, x, y, node_list):
        # Find the index of the nearest node in the list
        distances = [self.dist_and_angle(x, y, node.x, node.y)[0] for node in node_list]
        return distances.index(min(distances))

    def expand(self, random_x, random_y, nearest_x, nearest_y, offset, map):
        # Expand the tree by generating a new node
        angle = self.dist_and_angle(nearest_x, nearest_y, random_x, random_y)[1]
        new_x = nearest_x + offset * np.cos(angle)
        new_y = nearest_y + offset * np.sin(angle)
        width, height = map.shape

        expand = 0 <= new_y < width and 0 <= new_x < height and not self.collision(new_x, new_y, nearest_x, nearest_y, map)

        return new_x, new_y, expand

    def extend_path(self, Tree, goal_node, map):
        # Extend the path towards the goal node
        x, y = Tree[-1].x, Tree[-1].y
        nearest_index_b = self.nearest_node(x, y, goal_node)
        nearest_x, nearest_y = goal_node[nearest_index_b].x, goal_node[nearest_index_b].y

        extend_connect = not self.collision(x, y, nearest_x, nearest_y, map)

        return extend_connect, nearest_index_b

    def location_coordinates(self, target):
        # Set the goal based on the target object
        object_positions = {
            "rack": (760, 248),
            "cushion": (1105, 450),
            "lamp": (990, 742),
            "stair": (1132, 67),
            "cooktop": (338, 581)
        }
        self.target = target
        self.goal = object_positions.get(target, (0, 0))

    def construct_path(self, tree):
        # Construct the path from the tree
        path = []
        for i in range(len(tree[-1].x_parent)):
            path.append((tree[-1].x_parent[i], tree[-1].y_parent[i]))

        Nodes(self.goal[0], self.goal[1]).x_parent.reverse()
        Nodes(self.goal[0], self.goal[1]).y_parent.reverse()

        for i in range(len(Nodes(self.goal[0], self.goal[1]).x_parent)):
            path.append((Nodes(self.goal[0], self.goal[1]).x_parent[i],
                         Nodes(self.goal[0], self.goal[1]).y_parent[i]))
        return path

    def transform_path(self, path, width, height):
        # Transform the path coordinates
        width_transform = width / 17
        height_transform = height / 11
        path[:, 0] = path[:, 0] / width_transform - 6
        path[:, 1] = 7 - path[:, 1] / height_transform
        return path

    def rnd_point(self, height, width):
        # Generate a random point within the image boundaries
        random_x = random.randint(0, width)
        random_y = random.randint(0, height)
        return (random_x, random_y)
   
    def visualize_tree(self, tree):
        # Visualize the tree
        for node in tree:
            for i in range(len(node.x_parent) - 1):
                cv2.line(self.map, (int(node.x_parent[i]), int(node.y_parent[i])),
                         (int(node.x_parent[i + 1]), int(node.y_parent[i + 1])),
                         (0, 255, 255), thickness=1, lineType=8)
                cv2.circle(self.map, (int(node.x_parent[i]), int(node.y_parent[i])), 2,
                           (0, 255, 255), thickness=3, lineType=8)
        cv2.imwrite("RRT_Path/" + str(i) + ".jpg", self.map)
        cv2.imshow("image", self.map)
        cv2.waitKey(1)

    def visualize_path(self, path):
        # Visualize the path
        for i in range(len(path) - 1):
            cv2.line(self.map, (int(path[i][0]), int(path[i][1])),
                     (int(path[i + 1][0]), int(path[i + 1][1])),
                     (255, 100, 0), thickness=2, lineType=8)

        cv2.imshow("image", self.map)
        cv2.waitKey(1)

        # Save the image
        if self.target == " ":
            cv2.imwrite("rrt.jpg", self.map)
        else:
            cv2.imwrite("RRT_Path/" + self.target + ".jpg", self.map)

        # Check if the last point of the path is close to the goal
        last_point = path[-1]
        goal_distance = math.sqrt((last_point[0] - self.goal[0]) ** 2 + (last_point[1] - self.goal[1]) ** 2)
        if goal_distance < self.offset:
            # If close, visualize and save the image of the path connecting to the goal
            cv2.line(self.map, (int(last_point[0]), int(last_point[1])),
                     (int(self.goal[0]), int(self.goal[1])),
                     (0, 255, 0), thickness=2, lineType=8)
            cv2.imshow("image", self.map)
            cv2.waitKey(1)
            cv2.imwrite("RRT_Path/final_path_to_goal.jpg", self.map)
        
    def rrt(self, target):
        # Perform RRT path planning
        if target != " ":
            self.location_coordinates(target)
            print("Find the target!!")
        else:
            print("No object target.")

        height, width = self.dilation.shape

        self.start_nodes[0] = Nodes(self.start[0], self.start[1])
        self.start_nodes[0].x_parent.append(self.start[0])
        self.start_nodes[0].y_parent.append(self.start[1])

        threshold_distance = 50  # Adjust this threshold as needed

        for i in range(1, self.iteration + 1):
            Tree_A = self.start_nodes

            random_x, random_y = self.rnd_point(height, width)
            nearest_index = self.nearest_node(random_x, random_y, Tree_A)
            nearest_x, nearest_y = Tree_A[nearest_index].x, Tree_A[nearest_index].y
            new_x, new_y, expand = self.expand(random_x, random_y,
                                               nearest_x, nearest_y,
                                               self.offset, self.dilation)

            if expand:
                Tree_A.append(Nodes(new_x, new_y))
                Tree_A[-1].x_parent = Tree_A[nearest_index].x_parent + [new_x]
                Tree_A[-1].y_parent = Tree_A[nearest_index].y_parent + [new_y]

                self.visualize_tree(Tree_A)

                extend_connect, index = self.extend_path(Tree_A, [Nodes(self.goal[0], self.goal[1])], self.dilation)

                # Check if the last point of the path is close to the goal
                last_point = Tree_A[-1]
                goal_distance = math.sqrt((last_point.x - self.goal[0]) ** 2 + (last_point.y - self.goal[1]) ** 2)

                if extend_connect and goal_distance < threshold_distance:
                    path = self.construct_path(Tree_A)
                    self.visualize_path(path)
                    break

            i = i + 1

        if i == self.iteration:
            print("Can't find the path, out of iteration")

        path = np.asarray(path)
        path = self.transform_path(path, width, height)
        return path
# click on the picture to get the start point
def click_mouse(event, u, v, flags, param):
    global coordinates
    if event == cv2.EVENT_LBUTTONDBLCLK:
        cv2.circle(rrt.map, (u, v), 5, (255, 100, 0), -1)
        coordinates.append(u)
        coordinates.append(v)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parameters:')
    
    parser.add_argument('-t', type=str, default="cooktop", metavar='END',
                        action='store', dest='End',
                        help='The target object of the Navigation')
    args = parser.parse_args()

    try:
        os.system("rm -rf RRT_Path")
    except:
        print("Directory is not exist")
    os.mkdir("RRT_Path")

    target = args.End
    rrt = RRT('map.png', 32, 10000)

    coordinates = []
    print("Set the start point by double click on the image")
    print("then press ESC to exit")
    cv2.namedWindow('image')
    cv2.setMouseCallback('image', click_mouse)
    while 1:
        cv2.imshow('image', rrt.map)
        k = cv2.waitKey(20) & 0xFF
        if k == 27:
            break
    rrt.start = (coordinates[0], coordinates[1])
    path = rrt.rrt(target)
    np.save('path', path)
