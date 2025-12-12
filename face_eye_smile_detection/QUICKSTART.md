# Quick Start Guide

Get the Face, Eye & Smile Detection system running in 3 simple steps!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Verify Installation

Run the test script to check if everything is set up correctly:

```bash
python test_setup.py
```

This will verify:
- ✓ Python version
- ✓ OpenCV installation
- ✓ NumPy installation
- ✓ Haar Cascade XML files
- ✓ Camera availability

## Step 3: Run the Application

```bash
python main.py
```

## Controls

- **Press 'q'**: Quit the application
- **Resize window**: Drag window corners

## Expected Behavior

When you run the application:

1. A window will open showing your webcam feed
2. Detected faces will be highlighted with **blue** rectangles
3. Detected eyes will be highlighted with **green** rectangles
4. Detected smiles will be highlighted with **yellow** rectangles
5. FPS counter appears in the top-left corner

## Troubleshooting

### Camera Not Working?
- Try different camera index: Edit `main.py` line with `initialize_camera(0)` → change to `1` or `2`
- Close other apps using the camera (Zoom, Skype, etc.)

### Slow Performance?
- Lower the resolution in `main.py`:
  ```python
  self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
  self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
  ```

### Smile Not Detected?
- Make a big, wide smile (show teeth)
- Ensure good lighting on your face
- See README.md for parameter tuning

## Need More Help?

See the full [README.md](README.md) for detailed documentation.
