"""
Setup Verification Script
Tests if all dependencies and models are correctly installed
"""

import sys
import os
from pathlib import Path

def print_header(text):
    """Print formatted section header"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)

def print_status(item, status, details=""):
    """Print status line with checkmark or X"""
    symbol = "✓" if status else "✗"
    status_text = "OK" if status else "FAIL"
    print(f"{symbol} {item}: {status_text}", end="")
    if details:
        print(f" - {details}")
    else:
        print()

def test_python_version():
    """Check Python version"""
    print_header("Python Version Check")
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"

    is_compatible = version.major == 3 and version.minor >= 8
    print_status("Python Version", is_compatible, version_str)

    if not is_compatible:
        print("  ⚠ Warning: Python 3.8+ recommended")

    return is_compatible

def test_opencv():
    """Check OpenCV installation"""
    print_header("OpenCV Installation Check")

    try:
        import cv2
        version = cv2.__version__
        print_status("OpenCV (cv2)", True, f"v{version}")

        # Test basic functionality
        test_cascade = cv2.CascadeClassifier()
        print_status("OpenCV CascadeClassifier", True, "Available")

        return True
    except ImportError as e:
        print_status("OpenCV (cv2)", False, str(e))
        print("  → Install with: pip install opencv-python")
        return False

def test_numpy():
    """Check NumPy installation"""
    print_header("NumPy Installation Check")

    try:
        import numpy as np
        version = np.__version__
        print_status("NumPy", True, f"v{version}")
        return True
    except ImportError as e:
        print_status("NumPy", False, str(e))
        print("  → Install with: pip install numpy")
        return False

def test_haar_cascades():
    """Check if Haar Cascade XML files exist"""
    print_header("Haar Cascade Models Check")

    project_root = Path(__file__).parent
    models_dir = project_root / "models"

    required_files = [
        "haarcascade_frontalface_default.xml",
        "haarcascade_eye.xml",
        "haarcascade_smile.xml"
    ]

    all_exist = True

    for filename in required_files:
        filepath = models_dir / filename
        exists = filepath.exists()
        print_status(filename, exists, str(filepath) if exists else "Not found")
        all_exist = all_exist and exists

    if not all_exist:
        print("\n  → Download missing files from:")
        print("     https://github.com/opencv/opencv/tree/master/data/haarcascades")

    return all_exist

def test_camera():
    """Check if camera is available"""
    print_header("Camera Availability Check")

    try:
        import cv2

        # Try to open default camera
        cap = cv2.VideoCapture(0)
        is_opened = cap.isOpened()

        if is_opened:
            # Try to read a frame
            ret, frame = cap.read()
            if ret:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print_status("Camera (index 0)", True, f"{width}x{height}")
            else:
                print_status("Camera (index 0)", False, "Cannot read frames")
                is_opened = False

            cap.release()
        else:
            print_status("Camera (index 0)", False, "Cannot open")
            print("  ⚠ Check if camera is connected and not in use")

        return is_opened

    except Exception as e:
        print_status("Camera Test", False, str(e))
        return False

def test_project_structure():
    """Check if project structure is correct"""
    print_header("Project Structure Check")

    project_root = Path(__file__).parent

    required_structure = {
        "main.py": "Main application",
        "detectors/face_detector.py": "Face detector module",
        "detectors/eye_detector.py": "Eye detector module",
        "detectors/smile_detector.py": "Smile detector module",
        "utils/draw_utils.py": "Drawing utilities",
        "models/": "Haar Cascade models directory",
        "requirements.txt": "Dependencies file",
        "README.md": "Documentation"
    }

    all_exist = True

    for path, description in required_structure.items():
        full_path = project_root / path
        exists = full_path.exists()
        print_status(description, exists, path)
        all_exist = all_exist and exists

    return all_exist

def main():
    """Run all tests"""
    print("\n" + "█"*60)
    print("█" + " "*58 + "█")
    print("█" + "  Face, Eye & Smile Detection - Setup Verification".center(58) + "█")
    print("█" + " "*58 + "█")
    print("█"*60)

    results = {}

    # Run all tests
    results['python'] = test_python_version()
    results['opencv'] = test_opencv()
    results['numpy'] = test_numpy()
    results['structure'] = test_project_structure()
    results['models'] = test_haar_cascades()
    results['camera'] = test_camera()

    # Summary
    print_header("Summary")

    total = len(results)
    passed = sum(results.values())

    print(f"\nTests Passed: {passed}/{total}")

    if passed == total:
        print("\n✓ All checks passed! You're ready to run the application.")
        print("\n  Run: python main.py")
    else:
        print("\n✗ Some checks failed. Please fix the issues above.")
        print("\n  Common fixes:")
        print("    • Install dependencies: pip install -r requirements.txt")
        print("    • Download Haar Cascade models (see README.md)")
        print("    • Check camera connection")

    print("\n" + "="*60 + "\n")

    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
