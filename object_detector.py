# FILENAME: object_detector.py

import cv2
import numpy as np
import os

# --- IMPORTANT ---
ITEM_TEMPLATE_PATH = os.path.join("assets", "item.png")
REPLAY_BTN_PATH = os.path.join("assets", "replay_button.png") # This is the 'No Thanks' button

# --- Template Cache ---
try:
    ITEM_TEMPLATE = cv2.imread(ITEM_TEMPLATE_PATH, cv2.IMREAD_GRAYSCALE)
    ITEM_T_W, ITEM_T_H = ITEM_TEMPLATE.shape[::-1]
except Exception:
    ITEM_TEMPLATE = None
    print("Warning: Item template missing or failed to load. Item tracking disabled.")

try:
    REPLAY_TEMPLATE = cv2.imread(REPLAY_BTN_PATH, cv2.IMREAD_GRAYSCALE)
    REPLAY_T_W, REPLAY_T_H = REPLAY_TEMPLATE.shape[::-1]
except Exception:
    REPLAY_TEMPLATE = None
    print("Warning: Replay template ('No Thanks' button) missing or failed to load. Auto-restart disabled.")


def detect_objects(frame, template, t_w, t_h, threshold=0.8):
    """Helper function to find all occurrences of a template."""
    if template is None:
        return []

    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(frame_gray, template, cv2.TM_CCOEFF_NORMED)
    loc = np.where(res >= threshold)
    
    detections = []
    for pt in zip(*loc[::-1]):
        detections.append((pt[0], pt[1]))

    # Basic non-maxima suppression
    filtered_detections = []
    while detections:
        r1_x, r1_y = detections.pop(0)
        center_x = r1_x + t_w // 2
        center_y = r1_y + t_h // 2
        filtered_detections.append((center_x, center_y))
        
        detections = [
            (r2_x, r2_y) for (r2_x, r2_y) in detections 
            if abs(r1_x - r2_x) > t_w * 0.5 or abs(r1_y - r2_y) > t_h * 0.5
        ]
        
    return filtered_detections

def detect_items(frame):
    """Detects all collectible items in the frame."""
    if ITEM_TEMPLATE is None:
        return []
    return detect_objects(frame, ITEM_TEMPLATE, ITEM_T_W, ITEM_T_H, threshold=0.8)

def find_first_match(frame, template_key="replay", threshold=0.8):
    """Finds the first match for a UI element (e.g., replay button)."""
    template, t_w, t_h = None, 0, 0
    
    if template_key == "replay" and REPLAY_TEMPLATE is not None:
        template, t_w, t_h = REPLAY_TEMPLATE, REPLAY_T_W, REPLAY_T_H
    else:
        return None 

    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(frame_gray, template, cv2.TM_CCOEFF_NORMED)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

    if max_val >= threshold: 
        center_x = max_loc[0] + t_w // 2
        center_y = max_loc[1] + t_h // 2
        return (center_x, center_y)
        
    return None