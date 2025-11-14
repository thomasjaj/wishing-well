# FILENAME: motion_detector.py

import cv2
import numpy as np
import time

# Initialize the background subtractor (Gaussian Mixture Model)
# This will adapt to the static background and highlight moving objects.
# We make it global so the main loop can access and reset it on game start.
background_subtractor = cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=16, detectShadows=False)
def detect_moving_objects(frame, threshold_area=500):
    """
    Detects moving objects using background subtraction.
    Returns: A list of (x, y) center coordinates for each moving object.
    """
    global background_subtractor

    # Apply background subtraction
    mask = background_subtractor.apply(frame)

    # Clean up the mask by applying morphological operations
    # Opening: removes small noise
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    # Dilation: grows the white areas (moving objects)
    mask = cv2.dilate(mask, kernel, iterations=2)

    # Find contours (outlines of the moving areas)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    moving_objects = []
    
    # Iterate through contours and filter by size
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > threshold_area: # Filter out small noise
            # Get the bounding box of the moving area
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate the center of the moving area
            center_x = x + w // 2
            center_y = y + h // 2

            # Only consider objects that are above the bucket line
            if center_y < 850: 
                moving_objects.append((center_x, center_y))

    return moving_objects