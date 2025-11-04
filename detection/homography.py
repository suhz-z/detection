import cv2
import numpy as np

class HomographyCalibrator:
    def __init__(self, img_points, world_points):
        self.matrix, _ = cv2.findHomography(img_points, world_points)

    def image_to_world(self, pt):
        p = np.array([pt[0], pt[1], 1.0]).reshape(3,1)
        wp = np.dot(self.matrix, p)
        wp /= wp[2]
        return wp[:2].flatten()