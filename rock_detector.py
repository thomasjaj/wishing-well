# FILENAME: rock_detector.py

import cv2
import numpy as np
import os

# --- Load Rock Template ---
ROCK_TEMPLATE_PATH = os.path.join("assets", "rock.png")
try:
    ROCK_TEMPLATE = cv2.imread(ROCK_TEMPLATE_PATH, cv2.IMREAD_GRAYSCALE)
    if ROCK_TEMPLATE is None:
        raise FileNotFoundError(f"Could not load rock template from {ROCK_TEMPLATE_PATH}")
    ROCK_T_W, ROCK_T_H = ROCK_TEMPLATE.shape[::-1]
except Exception as e:
    print(f"FATAL ERROR: {e}")
    print("Please make sure 'assets/rock.png' exists.")
    ROCK_TEMPLATE = None

def detect_rocks(frame, threshold=0.75):
    """
    Finds all rocks in the frame using template matching (TM_CCOEFF_NORMED, Threshold=0.75).
    Returns: A list of (x, y) center coordinates for each detected rock.
    """
    if ROCK_TEMPLATE is None:
        return []

    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(frame_gray, ROCK_TEMPLATE, cv2.TM_CCOEFF_NORMED)
    
    loc = np.where(res >= threshold)
    
    detections = []
    for pt in zip(*loc[::-1]):
        detections.append((pt[0], pt[1]))

    # Basic non-maxima suppression to group overlapping boxes
    filtered_detections = []
    while detections:
        r1_x, r1_y = detections.pop(0)
        center_x = r1_x + ROCK_T_W // 2
        center_y = r1_y + ROCK_T_H // 2
        filtered_detections.append((center_x, center_y))
        
        detections = [
            (r2_x, r2_y) for (r2_x, r2_y) in detections 
            if abs(r1_x - r2_x) > ROCK_T_W * 0.5 or abs(r1_y - r2_y) > ROCK_T_H * 0.5
        ]
        
    return filtered_detections
