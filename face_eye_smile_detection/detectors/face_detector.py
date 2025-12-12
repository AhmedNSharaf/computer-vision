"""
Face Detector Module
Uses Haar Cascade classifier for detecting faces in images/video frames
"""

import cv2
import os


class FaceDetector:
    """
    Face detection using Haar Cascade classifier

    Attributes:
        cascade: cv2.CascadeClassifier object for face detection
        scale_factor: Parameter specifying how much the image size is reduced at each image scale
        min_neighbors: Parameter specifying how many neighbors each candidate rectangle should have
        min_size: Minimum possible object size. Objects smaller than this are ignored
    """

    def __init__(self, model_path, scale_factor=1.1, min_neighbors=5, min_size=(30, 30)):
        """
        Initialize Face Detector

        Args:
            model_path (str): Path to the Haar Cascade XML file
            scale_factor (float): Image pyramid scale reduction factor (default: 1.1)
            min_neighbors (int): Minimum number of neighbor rectangles (default: 5)
            min_size (tuple): Minimum detection window size (default: (30, 30))

        Raises:
            FileNotFoundError: If the cascade file doesn't exist
            ValueError: If cascade file fails to load
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Haar Cascade file not found: {model_path}")

        self.cascade = cv2.CascadeClassifier(model_path)

        if self.cascade.empty():
            raise ValueError(f"Failed to load Haar Cascade from: {model_path}")

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, gray_frame):
        """
        Detect faces in a grayscale image

        Args:
            gray_frame (numpy.ndarray): Grayscale image frame

        Returns:
            list: List of tuples containing (x, y, w, h) for each detected face
                  Empty list if no faces detected
        """
        faces = self.cascade.detectMultiScale(
            gray_frame,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        # Convert numpy array to list of tuples for consistency
        return [tuple(face) for face in faces]

    def set_parameters(self, scale_factor=None, min_neighbors=None, min_size=None):
        """
        Update detection parameters dynamically

        Args:
            scale_factor (float, optional): New scale factor
            min_neighbors (int, optional): New min neighbors value
            min_size (tuple, optional): New minimum size
        """
        if scale_factor is not None:
            self.scale_factor = scale_factor
        if min_neighbors is not None:
            self.min_neighbors = min_neighbors
        if min_size is not None:
            self.min_size = min_size
