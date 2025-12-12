"""
Real-Time Face, Eye, and Smile Detection
Main application for detecting faces, eyes, and smiles using webcam feed

Press 'q' to quit the application
"""

import cv2
import os
import sys
import time
from pathlib import Path

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from detectors.face_detector import FaceDetector
from detectors.eye_detector import EyeDetector
from detectors.smile_detector import SmileDetector
from utils.draw_utils import draw_face_detection, draw_fps, draw_detection_count


class FaceEyeSmileDetectionApp:
    """
    Main application class for real-time face, eye, and smile detection
    """

    def __init__(self):
        """Initialize the application with all detectors and video capture"""
        self.cap = None
        self.face_detector = None
        self.eye_detector = None
        self.smile_detector = None
        self.window_name = "Face, Eye & Smile Detection"

        # FPS calculation variables
        self.fps = 0.0
        self.frame_count = 0
        self.fps_start_time = time.time()
        self.fps_update_interval = 10  # Update FPS every N frames

    def initialize_camera(self, camera_index=0):
        """
        Initialize video capture from webcam

        Args:
            camera_index (int): Camera device index (default: 0)

        Returns:
            bool: True if successful, False otherwise
        """
        print(f"[INFO] Initializing camera (index: {camera_index})...")

        self.cap = cv2.VideoCapture(camera_index)

        if not self.cap.isOpened():
            print(f"[ERROR] Failed to open camera with index {camera_index}")
            print("[INFO] Troubleshooting tips:")
            print("  1. Ensure your webcam is connected")
            print("  2. Check if another application is using the camera")
            print("  3. Try a different camera index (0, 1, 2, etc.)")
            return False

        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        print(f"[INFO] Camera initialized: {int(actual_width)}x{int(actual_height)} @ {int(actual_fps)} FPS")
        return True

    def initialize_detectors(self):
        """
        Initialize all Haar Cascade detectors

        Returns:
            bool: True if all detectors loaded successfully, False otherwise
        """
        print("[INFO] Loading Haar Cascade models...")

        models_dir = PROJECT_ROOT / "models"

        # Define model paths
        face_cascade_path = models_dir / "haarcascade_frontalface_default.xml"
        eye_cascade_path = models_dir / "haarcascade_eye.xml"
        smile_cascade_path = models_dir / "haarcascade_smile.xml"

        try:
            # Initialize Face Detector
            print(f"[INFO] Loading face detector: {face_cascade_path}")
            self.face_detector = FaceDetector(
                str(face_cascade_path),
                scale_factor=1.1,
                min_neighbors=5,
                min_size=(30, 30)
            )
            print("[INFO] Face detector loaded successfully")

            # Initialize Eye Detector
            print(f"[INFO] Loading eye detector: {eye_cascade_path}")
            self.eye_detector = EyeDetector(
                str(eye_cascade_path),
                scale_factor=1.1,
                min_neighbors=10,
                min_size=(20, 20)
            )
            print("[INFO] Eye detector loaded successfully")

            # Initialize Smile Detector
            print(f"[INFO] Loading smile detector: {smile_cascade_path}")
            self.smile_detector = SmileDetector(
                str(smile_cascade_path),
                scale_factor=1.8,
                min_neighbors=20,
                min_size=(25, 25)
            )
            print("[INFO] Smile detector loaded successfully")

            print("[INFO] All detectors initialized successfully")
            return True

        except FileNotFoundError as e:
            print(f"[ERROR] {e}")
            print(f"[INFO] Please ensure Haar Cascade XML files are in: {models_dir}")
            print("[INFO] Download from: https://github.com/opencv/opencv/tree/master/data/haarcascades")
            return False

        except ValueError as e:
            print(f"[ERROR] {e}")
            return False

    def calculate_fps(self):
        """
        Calculate current frames per second

        Returns:
            float: Current FPS
        """
        self.frame_count += 1

        if self.frame_count >= self.fps_update_interval:
            current_time = time.time()
            elapsed = current_time - self.fps_start_time

            if elapsed > 0:
                self.fps = self.frame_count / elapsed

            # Reset counters
            self.frame_count = 0
            self.fps_start_time = current_time

        return self.fps

    def process_frame(self, frame):
        """
        Process a single frame: detect faces, eyes, and smiles

        Args:
            frame (numpy.ndarray): Input BGR frame

        Returns:
            tuple: (processed_frame, total_eyes, total_smiles)
        """
        # Convert to grayscale for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = self.face_detector.detect(gray)

        total_eyes = 0
        total_smiles = 0

        # Process each detected face
        for face_box in faces:
            x, y, w, h = face_box

            # Extract face ROI (Region of Interest)
            roi_gray = gray[y:y+h, x:x+w]

            # Detect eyes in face ROI
            eyes = self.eye_detector.detect(roi_gray)
            total_eyes += len(eyes)

            # Detect smiles in face ROI
            smiles = self.smile_detector.detect(roi_gray)
            total_smiles += len(smiles)

            # Draw all detections for this face
            draw_face_detection(frame, face_box, eyes, smiles, thickness=2)

        return frame, total_eyes, total_smiles

    def run(self):
        """
        Main application loop for real-time detection
        """
        # Initialize camera
        if not self.initialize_camera():
            return

        # Initialize detectors
        if not self.initialize_detectors():
            self.cleanup()
            return

        # Create resizable window
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        print("\n" + "="*60)
        print("[INFO] Starting real-time detection...")
        print("[INFO] Press 'q' to quit")
        print("="*60 + "\n")

        try:
            while True:
                # Capture frame
                ret, frame = self.cap.read()

                if not ret:
                    print("[ERROR] Failed to read frame from camera")
                    break

                # Process frame: detect faces, eyes, and smiles
                processed_frame, eye_count, smile_count = self.process_frame(frame)

                # Calculate and draw FPS
                current_fps = self.calculate_fps()
                draw_fps(processed_frame, current_fps, position=(10, 30))

                # Draw detection statistics (optional)
                # Uncomment the line below to show detection counts
                # draw_detection_count(processed_frame, len(faces), eye_count, smile_count)

                # Display the frame
                cv2.imshow(self.window_name, processed_frame)

                # Check for 'q' key to exit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n[INFO] Quit signal received")
                    break

        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")

        except Exception as e:
            print(f"\n[ERROR] Unexpected error: {e}")
            import traceback
            traceback.print_exc()

        finally:
            self.cleanup()

    def cleanup(self):
        """Release resources and close windows"""
        print("[INFO] Cleaning up resources...")

        if self.cap is not None:
            self.cap.release()

        cv2.destroyAllWindows()
        print("[INFO] Application closed successfully")


def main():
    """Entry point of the application"""
    print("="*60)
    print("  Real-Time Face, Eye & Smile Detection")
    print("  Using Haar Cascade Classifiers")
    print("="*60)

    app = FaceEyeSmileDetectionApp()
    app.run()


if __name__ == "__main__":
    main()
