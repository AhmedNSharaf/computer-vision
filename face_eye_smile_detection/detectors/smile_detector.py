"""
Smile Detector Module
Uses Haar Cascade classifier for detecting smiles within face regions
"""

import cv2
import os


class SmileDetector:
    """
    Smile detection using Haar Cascade classifier
    Designed to work on face ROI (Region of Interest) for better accuracy

    Attributes:
        cascade: cv2.CascadeClassifier object for smile detection
        scale_factor: Parameter specifying how much the image size is reduced at each image scale
        min_neighbors: Parameter specifying how many neighbors each candidate rectangle should have
        min_size: Minimum possible object size. Objects smaller than this are ignored
    """

    def __init__(self, model_path, scale_factor=1.8, min_neighbors=20, min_size=(25, 25)):
        """
        Initialize Smile Detector

        Args:
            model_path (str): Path to the Haar Cascade XML file for smiles
            scale_factor (float): Image pyramid scale reduction factor (default: 1.8)
                                 Higher value for smiles to reduce false positives
            min_neighbors (int): Minimum number of neighbor rectangles (default: 20)
                                Higher value reduces false positives (important for smiles)
            min_size (tuple): Minimum detection window size (default: (25, 25))

        Raises:
            FileNotFoundError: If the cascade file doesn't exist
            ValueError: If cascade file fails to load

        Note:
            Smile detection uses stricter parameters (higher scale_factor and min_neighbors)
            to reduce false positives, as mouth features can be easily confused with other patterns
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Haar Cascade file not found: {model_path}")

        self.cascade = cv2.CascadeClassifier(model_path)

        if self.cascade.empty():
            raise ValueError(f"Failed to load Haar Cascade from: {model_path}")

        # Optimized parameters for smile detection (OpenCV recommended values)
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, roi_gray):
        """
        Detect smiles in a grayscale region of interest (typically face region)

        Args:
            roi_gray (numpy.ndarray): Grayscale image ROI (usually face region)

        Returns:
            list: List of tuples containing (x, y, w, h) for each detected smile
                  Coordinates are relative to the ROI, not the full frame
                  Empty list if no smile detected
        """
        smiles = self.cascade.detectMultiScale(
            roi_gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        # Convert numpy array to list of tuples for consistency
        return [tuple(smile) for smile in smiles]

    def detect_in_lower_face(self, roi_gray):
        """
        Detect smiles in the lower half of face ROI for better accuracy
        Smiles are typically in the lower 50% of a detected face

        Args:
            roi_gray (numpy.ndarray): Grayscale face ROI

        Returns:
            list: List of tuples containing (x, y, w, h) for detected smiles
                  Coordinates adjusted to full ROI coordinate system
        """
        height = roi_gray.shape[0]
        lower_face = roi_gray[int(height * 0.5):, :]

        smiles = self.detect(lower_face)

        # Adjust y-coordinate to be relative to full ROI
        adjusted_smiles = []
        offset_y = int(height * 0.5)
        for (x, y, w, h) in smiles:
            adjusted_smiles.append((x, y + offset_y, w, h))

        return adjusted_smiles

    def is_smiling(self, roi_gray, threshold=1):
        """
        Check if a smile is detected in the ROI

        Args:
            roi_gray (numpy.ndarray): Grayscale face ROI
            threshold (int): Minimum number of smile detections to consider as smiling

        Returns:
            bool: True if smile detected, False otherwise
        """
        smiles = self.detect(roi_gray)
        return len(smiles) >= threshold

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
