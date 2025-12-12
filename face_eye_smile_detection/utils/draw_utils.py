"""
Drawing Utilities Module
Provides functions for drawing detection results on video frames
"""

import cv2


# Color definitions (BGR format for OpenCV)
COLOR_FACE = (255, 0, 0)      # Blue
COLOR_EYES = (0, 255, 0)      # Green
COLOR_SMILE = (0, 0, 255)   # Red
COLOR_TEXT = (255, 255, 255)  # White
COLOR_FPS = (0, 255, 0)       # Green for FPS counter


def draw_rect(frame, box, color, label=None, thickness=2, padding=5):
    """
    Draw a single rectangle with optional label on the frame

    Args:
        frame (numpy.ndarray): Image frame to draw on
        box (tuple): Bounding box coordinates (x, y, w, h)
        color (tuple): BGR color tuple for the rectangle
        label (str, optional): Text label to display above rectangle
        thickness (int): Line thickness for rectangle (default: 2)
        padding (int): Padding between label and rectangle (default: 5)

    Returns:
        numpy.ndarray: Frame with rectangle drawn (modified in-place)
    """
    x, y, w, h = box

    # Draw rectangle
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

    # Draw label if provided
    if label:
        # Calculate text size for background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, font_thickness
        )

        # Position text above rectangle (with padding)
        text_x = x
        text_y = y - padding

        # Ensure text doesn't go above frame boundary
        if text_y - text_height < 0:
            text_y = y + h + text_height + padding

        # Draw background rectangle for text
        cv2.rectangle(
            frame,
            (text_x, text_y - text_height - 2),
            (text_x + text_width + 2, text_y + baseline),
            color,
            -1  # Filled rectangle
        )

        # Draw text
        cv2.putText(
            frame,
            label,
            (text_x, text_y),
            font,
            font_scale,
            COLOR_TEXT,
            font_thickness,
            cv2.LINE_AA
        )

    return frame


def draw_multiple(frame, boxes, color, label_prefix=None, thickness=2):
    """
    Draw multiple rectangles with optional labels on the frame

    Args:
        frame (numpy.ndarray): Image frame to draw on
        boxes (list): List of bounding box tuples (x, y, w, h)
        color (tuple): BGR color tuple for all rectangles
        label_prefix (str, optional): Prefix for labels (e.g., "Eye", "Smile")
                                     If provided, adds numbering (e.g., "Eye 1", "Eye 2")
        thickness (int): Line thickness for rectangles (default: 2)

    Returns:
        numpy.ndarray: Frame with rectangles drawn (modified in-place)
    """
    for idx, box in enumerate(boxes):
        label = None
        if label_prefix:
            if len(boxes) > 1:
                label = f"{label_prefix} {idx + 1}"
            else:
                label = label_prefix

        draw_rect(frame, box, color, label, thickness)

    return frame


def draw_face_detection(frame, face_box, eyes=None, smile=None, thickness=2):
    """
    Draw complete face detection results including face, eyes, and smile

    Args:
        frame (numpy.ndarray): Image frame to draw on
        face_box (tuple): Face bounding box (x, y, w, h)
        eyes (list, optional): List of eye bounding boxes relative to face ROI
        smile (list, optional): List of smile bounding boxes relative to face ROI
        thickness (int): Line thickness for all shapes (default: 2)

    Returns:
        numpy.ndarray: Frame with all detections drawn (modified in-place)
    """
    face_x, face_y, face_w, face_h = face_box

    # Draw face rectangle
    draw_rect(frame, face_box, COLOR_FACE, "Face", thickness)

    # Draw eyes if detected (convert ROI coordinates to frame coordinates)
    if eyes:
        eye_boxes_global = []
        for (ex, ey, ew, eh) in eyes:
            eye_boxes_global.append((face_x + ex, face_y + ey, ew, eh))
        draw_multiple(frame, eye_boxes_global, COLOR_EYES, "Eye", thickness)

    # Draw smile if detected (convert ROI coordinates to frame coordinates)
    if smile:
        smile_boxes_global = []
        for (sx, sy, sw, sh) in smile:
            smile_boxes_global.append((face_x + sx, face_y + sy, sw, sh))
        draw_multiple(frame, smile_boxes_global, COLOR_SMILE, "Smile", thickness)

    return frame


def draw_fps(frame, fps, position=(10, 30)):
    """
    Draw FPS counter on the frame

    Args:
        frame (numpy.ndarray): Image frame to draw on
        fps (float): Current frames per second
        position (tuple): (x, y) position for FPS text (default: top-left)

    Returns:
        numpy.ndarray: Frame with FPS drawn (modified in-place)
    """
    fps_text = f"FPS: {fps:.1f}"

    # Draw text with background for better visibility
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    font_thickness = 2

    # Get text size for background
    (text_width, text_height), baseline = cv2.getTextSize(
        fps_text, font, font_scale, font_thickness
    )

    x, y = position

    # Draw semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x - 5, y - text_height - 5),
        (x + text_width + 5, y + baseline + 5),
        (0, 0, 0),
        -1
    )
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Draw FPS text
    cv2.putText(
        frame,
        fps_text,
        position,
        font,
        font_scale,
        COLOR_FPS,
        font_thickness,
        cv2.LINE_AA
    )

    return frame


def draw_detection_count(frame, face_count, eye_count, smile_count, position=None):
    """
    Draw detection statistics on the frame

    Args:
        frame (numpy.ndarray): Image frame to draw on
        face_count (int): Number of faces detected
        eye_count (int): Number of eyes detected
        smile_count (int): Number of smiles detected
        position (tuple, optional): (x, y) position for text (default: bottom-left)

    Returns:
        numpy.ndarray: Frame with statistics drawn (modified in-place)
    """
    if position is None:
        # Default to bottom-left
        position = (10, frame.shape[0] - 60)

    stats_text = [
        f"Faces: {face_count}",
        f"Eyes: {eye_count}",
        f"Smiles: {smile_count}"
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_thickness = 1
    line_spacing = 20

    x, y = position

    for idx, text in enumerate(stats_text):
        text_y = y + (idx * line_spacing)
        cv2.putText(
            frame,
            text,
            (x, text_y),
            font,
            font_scale,
            COLOR_TEXT,
            font_thickness,
            cv2.LINE_AA
        )

    return frame
