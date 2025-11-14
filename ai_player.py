# FILENAME: ai_player.py - FINAL STABLE VERSION (Replay Button OG Coords Fixed)

import cv2
import time
import os
from enum import Enum
import numpy as np

# --- Local Imports ---
try:
    import adb_helpers
    import object_detector
    import motion_detector 
    
    # Template helpers use the template files for classification/tracking
    ROCK_TEMPLATE = cv2.imread(os.path.join("assets", "rock.png"), cv2.IMREAD_GRAYSCALE)
    BUCKET_TEMPLATE = cv2.imread(os.path.join("assets", "bucket_temp.png"), cv2.IMREAD_GRAYSCALE)
    ITEM_TEMPLATE = cv2.imread(os.path.join("assets", "item.png"), cv2.IMREAD_GRAYSCALE) 
    
    # START SCREEN TEMPLATE
    START_SCREEN_TEMPLATE = cv2.imread(os.path.join("assets", "start_screen.png"), cv2.IMREAD_GRAYSCALE)
    
    # GAME OVER TEMPLATES - CONFIRMED SCREENS
    REPLAY_BUTTON_OG_TEMPLATE = cv2.imread(os.path.join("assets", "replay_button.png"), cv2.IMREAD_GRAYSCALE)
    if REPLAY_BUTTON_OG_TEMPLATE is None:
        print("CRITICAL WARNING: replay_button.png template failed to load.")
        
    REPLAY_BUTTON_TEMPLATE = cv2.imread(os.path.join("assets", "replay_button2.png"), cv2.IMREAD_GRAYSCALE)
    if REPLAY_BUTTON_TEMPLATE is None:
        print("CRITICAL WARNING: replay_button2.png template failed to load.")
        
    # NEW BANNER TEMPLATE (Post-start pop-up)
    AFTER_START_BANNER_TEMPLATE = cv2.imread(os.path.join("assets", "afterstart.png"), cv2.IMREAD_GRAYSCALE)
    if AFTER_START_BANNER_TEMPLATE is None:
        print("CRITICAL WARNING: afterstart.png template failed to load. Post-start banner detection disabled.")

except Exception as e:
    print(f"ERROR: Import or template load failed. {e}")
    exit(1)

# --- Game Constants ---
SCREEN_W = 900  
SCREEN_H = 1600 
START_BUTTON = (400, 650) 
BANNER_DISMISSAL_TAP = (665, 870) 

# Coordinates for the two different replay buttons
REPLAY_V2_TAP_COORDS = (150, 1240) 
REPLAY_OG_TAP_COORDS = (400, 1200) # NEW FIX APPLIED HERE

ROCK_TRIGGER_Y = 200    
CENTER_X = 450  
BUCKET_TOLERANCE = 40
BUCKET_DETECTION_THRESHOLD = 0.85 
START_SCREEN_THRESHOLD = 0.35 
GAME_OVER_THRESHOLD = 0.70 
BANNER_THRESHOLD = 0.75 

# --- Custom Boundaries ---
LEFT_BOUNDARY = 160   
RIGHT_BOUNDARY = 828  

# --- Prediction Constant ---
PREDICTION_FACTOR = 15  
ESTIMATED_DX = 5

# --- Performance Constants ---
TARGET_FPS = 15                 
LOOP_DELAY = 1.0 / TARGET_FPS
MOVEMENT_COOLDOWN = 0.050       
POST_TAP_DELAY = 3.0 
BANNER_TAP_DELAY = 0.5 
GAME_OVER_DELAY = 1.5 

# --- Global Tracking Variable ---
last_known_bucket_x = CENTER_X 

# --- Template Classification Constants ---
CLASSIFY_MATCH_THRESHOLD = 0.75 
ROCK_T_W, ROCK_T_H = ROCK_TEMPLATE.shape[::-1] if ROCK_TEMPLATE is not None else (0, 0)
BUCKET_T_W, BUCKET_T_H = BUCKET_TEMPLATE.shape[::-1] if BUCKET_TEMPLATE is not None else (0, 0)

# --- Bot State Machine ---
class GameState(Enum):
    START = 1
    PLAYING = 2
    GAME_OVER = 3

# =============================================================================
#  HELPER FUNCTIONS (Screen Checks)
# =============================================================================

def is_start_screen_visible(frame):
    """Checks if the starting screen is visible."""
    if START_SCREEN_TEMPLATE is None: return False 
    
    # Check ROI for efficiency
    START_Y = 120
    END_Y = 600
    frame_roi = frame[START_Y:END_Y, 0:SCREEN_W]
    if frame_roi.size == 0: return False

    frame_gray = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(frame_gray, START_SCREEN_TEMPLATE, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)
    
    return max_val >= START_SCREEN_THRESHOLD

def is_banner_visible(frame):
    """Checks if the post-start banner is visible."""
    if AFTER_START_BANNER_TEMPLATE is None: return False

    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(frame_gray, AFTER_START_BANNER_TEMPLATE, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)

    return max_val >= BANNER_THRESHOLD

def is_game_over_screen(frame):
    """
    Checks for the two confirmed game over screens (replay_button.png and replay_button2.png).
    Returns the name of the template found and tap coordinates, otherwise None, None.
    """
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 1. Check for REPLAY_BUTTON_OG (replay_button.png) - Uses specific OG coordinates
    if REPLAY_BUTTON_OG_TEMPLATE is not None:
        res_og_replay = cv2.matchTemplate(frame_gray, REPLAY_BUTTON_OG_TEMPLATE, cv2.TM_CCOEFF_NORMED)
        _, max_val_og_replay, _, _ = cv2.minMaxLoc(res_og_replay)
        
        if max_val_og_replay >= GAME_OVER_THRESHOLD:
            return "REPLAY_BUTTON_OG", REPLAY_OG_TAP_COORDS

    # 2. Check for REPLAY_BUTTON_V2 (replay_button2.png) - Uses specific V2 coordinates
    if REPLAY_BUTTON_TEMPLATE is not None:
        res_replay = cv2.matchTemplate(frame_gray, REPLAY_BUTTON_TEMPLATE, cv2.TM_CCOEFF_NORMED)
        _, max_val_replay, _, _ = cv2.minMaxLoc(res_replay)
        
        if max_val_replay >= GAME_OVER_THRESHOLD:
            return "REPLAY_BUTTON_V2", REPLAY_V2_TAP_COORDS
        
    return None, None

def check_for_critical_screens(frame, current_state):
    """
    Checks for Start, Banner, or Game Over screens and executes the necessary action.
    Returns the new GameState and a boolean indicating if a tap occurred.
    """
    tapped = False
    new_state = current_state
    
    # --- PRIORITY 1: Handle Game Over Screens (highest priority to restart) ---
    game_over_template, tap_coords = is_game_over_screen(frame)
    if game_over_template:
        print(f"CRITICAL SCREEN: Game Over ({game_over_template}) detected. Tapping at {tap_coords}.")
        adb_helpers.tap_screen(tap_coords[0], tap_coords[1])
        time.sleep(GAME_OVER_DELAY) 
        new_state = GameState.GAME_OVER 
        tapped = True
        return new_state, tapped
        
    # --- PRIORITY 2: Handle Post-Start Banner (must be dismissed to play) ---
    if is_banner_visible(frame):
        print(f"CRITICAL SCREEN: Post-start banner detected. Tapping to dismiss at {BANNER_DISMISSAL_TAP}.")
        adb_helpers.tap_screen(BANNER_DISMISSAL_TAP[0], BANNER_DISMISSAL_TAP[1])
        time.sleep(BANNER_TAP_DELAY) 
        new_state = GameState.PLAYING 
        tapped = True
        return new_state, tapped
        
    # --- PRIORITY 3: Handle Start Screen (must transition to playing) ---
    if is_start_screen_visible(frame):
        if current_state != GameState.PLAYING:
            print(f"CRITICAL SCREEN: Start screen detected. Tapping 'Tap to Drop' at {START_BUTTON}.")
            adb_helpers.tap_screen(START_BUTTON[0], START_BUTTON[1])
            time.sleep(POST_TAP_DELAY) 
            
            motion_detector.background_subtractor = cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=16, detectShadows=False)
            global last_known_bucket_x
            last_known_bucket_x = CENTER_X 
            
            new_state = GameState.PLAYING
            tapped = True
            return new_state, tapped
        else:
            print("WARNING: Start screen detected while already in PLAYING state. Ignoring.")

    return new_state, tapped
    
# =============================================================================
#  HELPER FUNCTIONS (Game Logic)
# =============================================================================

def detect_bucket(frame):
    """Finds the bucket's position using template matching."""
    if BUCKET_TEMPLATE is None: return CENTER_X
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(frame_gray, BUCKET_TEMPLATE, cv2.TM_CCOEFF_NORMED)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

    if max_val >= BUCKET_DETECTION_THRESHOLD:
        return max_loc[0] + BUCKET_T_W // 2
    return CENTER_X 

def classify_object(frame, x, y):
    """Classifies a detected moving object as 'ROCK' or 'ITEM' (catch-all)."""
    WINDOW_SIZE = 150 
    x_start = max(0, x - WINDOW_SIZE // 2)
    y_start = max(0, y - WINDOW_SIZE // 2)
    x_end = min(SCREEN_W, x + WINDOW_SIZE // 2)
    y_end = min(SCREEN_H, y + WINDOW_SIZE // 2)

    cropped_area = frame[y_start:y_end, x_start:x_end]
    
    if cropped_area.size == 0:
        return 'UNKNOWN'

    cropped_gray = cv2.cvtColor(cropped_area, cv2.COLOR_BGR2GRAY)

    # 1. Check for ROCK (Priority Negative Match)
    if ROCK_TEMPLATE is not None:
        res_rock = cv2.matchTemplate(cropped_gray, ROCK_TEMPLATE, cv2.TM_CCOEFF_NORMED)
        _, max_val_rock, _, _ = cv2.minMaxLoc(res_rock)
        if max_val_rock >= CLASSIFY_MATCH_THRESHOLD:
            return 'ROCK'

    # 2. Assume everything else that moves is an ITEM
    if y < 700:
        return 'ITEM'
            
    return 'UNKNOWN'

def get_priority_objects(moving_objects, frame):
    """Classifies all moving objects and returns the highest priority target."""
    rocks = []
    items = []
    
    for x, y in moving_objects:
        estimated_dx = ESTIMATED_DX if x > CENTER_X else -ESTIMATED_DX 
        
        obj_type = classify_object(frame, x, y)
        if obj_type == 'ROCK':
            rocks.append((x, y, estimated_dx, 0))
        elif obj_type == 'ITEM':
            items.append((x, y, estimated_dx, 0))
            
    # Priority 1: Most Dangerous Rock (Lowest Y, but above the threshold)
    dangerous_rocks = [r for r in rocks if r[1] > ROCK_TRIGGER_Y]
    if dangerous_rocks:
        dangerous_rocks.sort(key=lambda r: r[1], reverse=True)
        x, y, dx, dy = dangerous_rocks[0]
        return ('ROCK', (x, y), (dx, dy))

    # Priority 2: Lowest Item
    if items:
        items.sort(key=lambda item: item[1], reverse=True)
        x, y, dx, dy = items[0]
        return ('ITEM', (x, y), (dx, dy))
        
    return ('NONE', (CENTER_X, 0), (0, 0)) 

# =============================================================================
#  MAIN BOT LOOP
# =============================================================================

def main():
    global last_known_bucket_x
    print("Starting AI Bot - State-Agnostic Screen Check Logic...")
    
    if ROCK_TEMPLATE is None or BUCKET_TEMPLATE is None:
        print("FATAL: Critical game templates (rock or bucket) are missing. Cannot start.")
        return

    current_state = GameState.START
    last_move_time = 0

    try:
        while True:
            loop_start_time = time.time()
            
            frame = adb_helpers.get_screenshot()
            if frame is None:
                print("Warning: Failed to capture screenshot. Checking ADB connection...")
                time.sleep(0.5)
                continue
            
            # --- NON-SEQUENTIAL CRITICAL SCREEN CHECK ---
            new_state, tapped = check_for_critical_screens(frame, current_state)
            
            if new_state != current_state:
                current_state = new_state
            
            if tapped:
                continue 

            # --- PLAYING State Execution ---
            if current_state == GameState.PLAYING:
                
                # 1. Detect Bucket Position 
                detected_bucket_x = detect_bucket(frame)
                if detected_bucket_x != CENTER_X:
                    last_known_bucket_x = detected_bucket_x
                bucket_x = last_known_bucket_x 
                
                # 2. Detect ALL Moving Objects
                moving_objects = motion_detector.detect_moving_objects(frame)
                
                # 3. Classify and Prioritize
                priority, target_coords, target_velocity = get_priority_objects(moving_objects, frame)
                
                # --- PREDICTIVE TARGETING ---
                target_x, target_y = target_coords
                target_dx, target_dy = target_velocity
                target_x_predicted = target_x + (target_dx * PREDICTION_FACTOR)
                target_x = target_x_predicted
                # --- END PREDICTIVE TARGETING ---

                # 4. Make Decision
                move_decision = "STAY"
                LEFT_LIMIT = LEFT_BOUNDARY
                RIGHT_LIMIT = RIGHT_BOUNDARY

                if priority == 'ROCK':
                    print(f"Bucket X: {bucket_x:.1f} | PRIORITY: AVOIDING rock at ({target_x:.1f}, {target_y}) [PREDICTED]")
                    
                    required_avoid_direction = "RIGHT" if target_x < bucket_x else "LEFT"
                    
                    if required_avoid_direction == "RIGHT":
                        if bucket_x >= RIGHT_LIMIT:
                            move_decision = "LEFT"
                        else:
                            move_decision = "RIGHT" 

                    elif required_avoid_direction == "LEFT":
                        if bucket_x <= LEFT_LIMIT:
                            move_decision = "RIGHT"
                        else:
                            move_decision = "LEFT"
                
                elif priority == 'ITEM':
                    print(f"Bucket X: {bucket_x:.1f} | TRACKING item at ({target_x:.1f}, {target_y}) [PREDICTED]")
                    
                    if target_x < bucket_x - BUCKET_TOLERANCE:
                        move_decision = "LEFT"
                    elif target_x > bucket_x + BUCKET_TOLERANCE:
                        move_decision = "RIGHT"
                
                # 5. Execute Movement 
                current_time = time.time()
                
                if priority == 'ROCK' or (current_time - last_move_time) > MOVEMENT_COOLDOWN:
                    
                    if move_decision == "LEFT":
                        if bucket_x > LEFT_LIMIT:
                            adb_helpers.move_left()
                            last_move_time = current_time
                            last_known_bucket_x -= 50 
                            print(f"  -> Moving LEFT. New X: {last_known_bucket_x:.1f}")
                        else:
                            print(f"  (Ignoring MOVE LEFT: Bucket X={bucket_x:.1f} at boundary {LEFT_LIMIT})")
                            
                    elif move_decision == "RIGHT":
                        if bucket_x < RIGHT_LIMIT:
                            adb_helpers.move_right()
                            last_move_time = current_time
                            last_known_bucket_x += 50 
                            print(f"  -> Moving RIGHT. New X: {last_known_bucket_x:.1f}")
                        else:
                            print(f"  (Ignoring MOVE RIGHT: Bucket X={bucket_x:.1f} at boundary {RIGHT_LIMIT})")
                    
                    last_known_bucket_x = max(LEFT_LIMIT, min(RIGHT_BOUNDARY, last_known_bucket_x))


            # --- Loop FPS Control ---
            elapsed_time = time.time() - loop_start_time
            sleep_time = LOOP_DELAY - elapsed_time
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nBot stopped by user.")
    except Exception as e:
        print(f"\nAn critical error occurred: {e}")
        print("Bot is stopping.")


if __name__ == "__main__":
    main()