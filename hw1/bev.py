import cv2
import numpy as np

points = []

class Projection(object):

    def __init__(self, image_path, points):
        """
            :param points: Selected pixels on top view(BEV) image
        """

        if type(image_path) != str:
            self.image = image_path
        else:
            self.image = cv2.imread(image_path)
        self.height, self.width, self.channels = self.image.shape

    def top_to_front(self, theta=0, phi=0, gamma=0, dx=0, dy=0, dz=0, fov=90):
        """
            Project the top view pixels to the front view pixels.
            :return: New pixels on perspective(front) view image
        """
        ### TODO ###
        print("The click point:")
        print(points)
        points_3D_list = []
        pixel_to_mid_Maxtrix = np.array([[-1,0,256],
                                         [0,-1,256],
                                         [0,0,1]])
        pixel_to_mid_Maxtrix_inv = np.linalg.inv(pixel_to_mid_Maxtrix)
        
        f = 256 # pixel/2
        focal_matrix = np.array([[f,0,0],
                                 [0,f,0],
                                 [0,0,1]])
        focal_matrix_inv = np.linalg.inv(focal_matrix)
        Z = 2.5 # top view the distance from top to ground is 2.5 (0,2.5,0)
        Z_matrix = np.array([[Z,0,0],
                             [0,Z,0],
                             [0,0,Z]])
        Z_matrix_inv = np.linalg.inv(Z_matrix)

        dim3_to_4 = np.array([[1,0,0,0],
                              [0,1,0,0],
                              [0,0,1,0]])
        top_to_front_matrix = np.array([[1,0,0,0],
                                        [0,0,-1,1.5],
                                        [0,1,0,0],
                                        [0,0,0,1]])

        tran_matrix_34 = np.dot(dim3_to_4,top_to_front_matrix)
        
        intrinsic_projection = np.dot(focal_matrix, tran_matrix_34)

        for i in points:
            points_3D = np.append(i,1) # to homogeneous coord
            pixel_to_mid = np.dot( pixel_to_mid_Maxtrix, points_3D) # to middle
            # print("Change to middle:")
            # print(pixel_to_mid,"\n")
            multiple_focal_inv = np.dot(focal_matrix_inv, pixel_to_mid) # devided by f
            multiple_Z = np.dot(Z_matrix, multiple_focal_inv) # multiple Z
            points_3D_list.append(multiple_Z) # get 3*1 matrix
        print("top view -> cam -> X,Y")
        print(points_3D_list,"\n")

        ### DO camera projection matrix ###
        new_pixels = []
        new_pixels_float = []
        for i in points_3D_list:
            print("-------------------------------------")
            points_4D = np.append(i,1) # homogeneous 4*1
            print("point_4D:", points_4D, "\n") 
            mul_f = np.dot(intrinsic_projection, points_4D) # 
            print("mul_f", mul_f, "\n")
            # devided_Z = np.dot(Z_matrix_inv,mul_f) # finish f/Z
            ## need to devide by "w"
            w = np.array([[mul_f[2],0,0],
                        [0,mul_f[2],0],
                        [0,0,mul_f[2]]])
            w_inv = np.linalg.inv(w)
            devided_w = np.dot(w_inv, mul_f)
            print("finish f/w: ", w_inv, "\n")
            change_cor = np.dot(pixel_to_mid_Maxtrix_inv, devided_w)
            print("change_cor: ", change_cor, "\n")
            final_uv_21 = change_cor[:2]
            print("###### Final_uv_21 is : ", final_uv_21, "###### \n")
            new_pixels_float.append(final_uv_21)
            print("-------------------------------------")
        
        new_pixels = [np.round(arr).astype(int) for arr in new_pixels_float]
        print("New pixels is", new_pixels, "\n")
        
        return new_pixels

    def show_image(self, new_pixels, img_name='projection.png', color=(0, 0, 255), alpha=0.4):
        """
            Show the projection result and fill the selected area on perspective(front) view image.
        """

        new_image = cv2.fillPoly(
            self.image.copy(), [np.array(new_pixels)], color)
        new_image = cv2.addWeighted(
            new_image, alpha, self.image, (1 - alpha), 0)

        cv2.imshow(
            f'Top to front view projection {img_name}', new_image)
        cv2.imwrite(img_name, new_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        return new_image


def click_event(event, x, y, flags, params):
    # checking for left mouse clicks
    if event == cv2.EVENT_LBUTTONDOWN:

        print(x, ' ', y)
        points.append([x, y])
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, str(x) + ',' + str(y), (x+5, y+5), font, 0.5, (0, 0, 255), 1)
        cv2.circle(img, (x, y), 3, (0, 0, 255), -1)
        cv2.imshow('image', img)

    # checking for right mouse clicks
    if event == cv2.EVENT_RBUTTONDOWN:

        print(x, ' ', y)
        font = cv2.FONT_HERSHEY_SIMPLEX
        b = img[y, x, 0]
        g = img[y, x, 1]
        r = img[y, x, 2]
        cv2.putText(img, str(b) + ',' + str(g) + ',' + str(r), (x, y), font, 1, (255, 255, 0), 2)
        cv2.imshow('image', img)


if __name__ == "__main__":

    pitch_ang = -90

    front_rgb = "bev_data/front1.png"
    top_rgb = "bev_data/bev1.png"

    # click the pixels on window
    img = cv2.imread(top_rgb, 1)
    # img2 = cv2.imread(front_rgb, 1)
    cv2.imshow('image', img)
    # cv2.imshow('image2', img2)
    cv2.setMouseCallback('image', click_event)
    cv2.waitKey(0)
    # cv2.destroyAllWindows()

    projection = Projection(front_rgb, points)
    new_pixels = projection.top_to_front(theta=pitch_ang)
    projection.show_image(new_pixels)
