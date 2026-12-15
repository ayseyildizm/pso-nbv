import cv2
import torch
import numpy as np

from perception.realsense_ros_capturer import RealsenseROSCapturer


class Perceiver:
    """
    Gets data from the camera and performs semantic segmentation and pose estimation.
    """

    def __init__(self):
        self.capturer = RealsenseROSCapturer()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_camera_info(self):
        camera_info, _, _ = self.capturer.get_frames()
        return camera_info

    def run(self):
        # Get data from camera
        camera_info, color_output, depth_output = self.capturer.get_frames()
        color_image = color_output["color_image"]
        depth_image = depth_output["depth_image"]
        points = depth_output["points"]
        # Return if no data
        if camera_info is None or color_image is None:
            print("[Perceiver] Perception paused. No data from camera.")
            return None, None, None
        # Color-based segmentation
        # Note: Only for the toy example. Replace with an object-detection
        # network in practice.
        segmentation_mask = self.color_segmentation(color_image)
        import numpy as _np
        _n_detected = int((_np.asarray(segmentation_mask) > 0).sum())
        print(f'[Perceiver] segmentation pixels detected: {_n_detected}')
        # Get semantics
        semantics = self.assign_semantics(camera_info, segmentation_mask)
        return depth_image, points, semantics

    def color_segmentation(self, color_image: np.array) -> np.array:
        """
        Perform color segmentation on the input image using OpenCV
        :param color_image: input color image
        :return: segmentation mask
        """
        # Convert BGR to HSV
        hsv_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2HSV)
        # Define range of red color in HSV
        lower_color = np.array([0, 50, 50])
        upper_color = np.array([10, 255, 255])
        # Threshold the HSV image to get only white colors
        segmentation_mask = cv2.inRange(hsv_image, lower_color, upper_color)
        return segmentation_mask

    def assign_semantics(self, camera_info, segmentation_mask) -> torch.tensor:
        """
        Assign the confidence scores and labels to the pixels in the image
        :param camera_info: camera information
        :param segmentation_mask: segmentation mask [H x W]
        :return: semantic confidence scores and labels [H x W x 2]
        """
        # Image size
        image_size = (camera_info.height, camera_info.width)
        # Create a mask that is log odds 0.9 if there's a semantic value and
        # log odds of 0.4 otherwise
        occupied_odds = self.log_odds(0.9)
        free_odds = self.log_odds(0.4)
        # Initialize the label mask as free
        score_mask = free_odds * torch.ones(
            image_size, dtype=torch.float32, device=self.device
        )
        # Initialize the label mask as background
        label_mask = -1 * torch.ones(
            image_size, dtype=torch.float32, device=self.device
        )
        # Assign the semantic labels
        score_mask[segmentation_mask > 0] = occupied_odds
        label_mask[segmentation_mask > 0] = 0
        semantics = torch.stack((score_mask, label_mask), dim=-1)
        return semantics

    def log_odds(self, p):
        return np.log(p / (1 - p))


    def extract_node_position(
        self,
        points: np.array,
        segmentation_mask: np.array,
        camera_pose: np.array,
    ):

        if points is None or points.size == 0:
            return None, None, False

        mask = (segmentation_mask > 0)
        if not mask.any():
            return None, None, False


        if points.ndim == 3:
            target_pts = points[mask]                 # (M, 3)
        else:

            target_pts = points[mask.flatten()]


        finite = np.isfinite(target_pts).all(axis=1)
        target_pts = target_pts[finite]
        if target_pts.shape[0] == 0:
            return None, None, False


        position = target_pts.mean(axis=0)
        cam_pos = np.asarray(camera_pose[:3], dtype=np.float64)
        view_dir = position - cam_pos
        view_dir_norm = np.linalg.norm(view_dir)
        if view_dir_norm < 1e-6:
            uncertainty = float(np.mean(target_pts.std(axis=0)))
        else:
            view_dir = view_dir / view_dir_norm
            projected = (target_pts - position) @ view_dir   # (M,)
            uncertainty = float(np.std(projected))

        uncertainty = max(uncertainty, 1e-3)

        return position.astype(np.float64), uncertainty, True

    def run_with_node_position(self, camera_pose: np.array):
        camera_info, color_output, depth_output = self.capturer.get_frames()
        color_image = color_output["color_image"]
        depth_image = depth_output["depth_image"]
        points = depth_output["points"]
        if camera_info is None or color_image is None:
            print("[Perceiver] Perception paused. No data from camera.")
            return None
        segmentation_mask = self.color_segmentation(color_image)
        semantics = self.assign_semantics(camera_info, segmentation_mask)

        position, uncertainty, detected = self.extract_node_position(
            points, segmentation_mask, camera_pose
        )

        return {
            "depth_image": depth_image,
            "points": points,
            "semantics": semantics,
            "node_position": position,         # np.ndarray (3,) or None
            "node_uncertainty": uncertainty,   # float or None
            "node_detected": detected,         # bool
        }
