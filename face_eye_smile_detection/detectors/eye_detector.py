"""
Eye Detector Module
Uses Haar Cascade classifier for detecting eyes within face regions
"""

import cv2
import os


class EyeDetector:
    """
    Eye detection using Haar Cascade classifier
    Designed to work on face ROI (Region of Interest) for better accuracy

    Attributes:
        cascade: cv2.CascadeClassifier object for eye detection
        scale_factor: Parameter specifying how much the image size is reduced at each image scale
        min_neighbors: Parameter specifying how many neighbors each candidate rectangle should have
        min_size: Minimum possible object size. Objects smaller than this are ignored
    """

    def __init__(self, model_path, scale_factor=1.1, min_neighbors=10, min_size=(20, 20)):
        """
        Initialize Eye Detector

        Args:
            model_path (str): Path to the Haar Cascade XML file for eyes
            scale_factor (float): Image pyramid scale reduction factor (default: 1.1)
            min_neighbors (int): Minimum number of neighbor rectangles (default: 10)
                                Higher values reduce false positives
            min_size (tuple): Minimum detection window size (default: (20, 20))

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

    def detect(self, roi_gray):
        """
        Detect eyes in a grayscale region of interest (typically face region)

        Args:
            roi_gray (numpy.ndarray): Grayscale image ROI (usually face region)

        Returns:
            list: List of tuples containing (x, y, w, h) for each detected eye
                  Coordinates are relative to the ROI, not the full frame
                  Empty list if no eyes detected
        """
        eyes = self.cascade.detectMultiScale(
            roi_gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        # Convert numpy array to list of tuples for consistency
        return [tuple(eye) for eye in eyes]

    def detect_in_upper_face(self, roi_gray):
        """
        Detect eyes in the upper half of face ROI for better accuracy
        Eyes are typically in the upper 60% of a detected face

        Args:
            roi_gray (numpy.ndarray): Grayscale face ROI

        Returns:
            list: List of tuples containing (x, y, w, h) for detected eyes
                  Coordinates adjusted to full ROI
        """
        height = roi_gray.shape[0]
        upper_face = roi_gray[0:int(height * 0.6), :]

        eyes = self.detect(upper_face)

        # No adjustment needed as coordinates are already relative to ROI
        return eyes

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
