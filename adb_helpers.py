# FILENAME: adb_helpers.py

import subprocess
import numpy as np
import cv2

def adb_command(cmd):
    """Executes a given adb command."""
    subprocess.run(cmd, shell=True, capture_output=True, text=True)

def get_screenshot():
    """
    Captures a screenshot via ADB and returns it as a numpy array (OpenCV frame).
    """
    cmd = "adb exec-out screencap -p"
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, check=True)
        
        if not result.stdout:
            print("Error: No data from screencap. Is ADB connected?")
            return None
            
        raw_image = np.frombuffer(result.stdout, np.uint8)
        frame = cv2.imdecode(raw_image, cv2.IMREAD_COLOR)

        if frame is None:
            print("Error: Failed to decode screenshot. ADB data might be corrupt.")
            return None
            
        return frame
        
    except subprocess.CalledProcessError as e:
        print(f"Error executing ADB screencap: {e}")
        print("Is the emulator connected? Try 'adb devices'")
        return None
    except Exception as e:
        print(f"An unexpected error occurred in get_screenshot: {e}")
        return None

def move_right():
    """Executes the exact ADB swipe command for moving right."""
    print("  -> MOVE RIGHT")
    cmd = "adb shell input swipe 800 760 1100 760 200"
    adb_command(cmd)

def move_left():
    """Executes the exact ADB swipe command for moving left."""
    print("  -> MOVE LEFT")
    cmd = "adb shell input swipe 800 760 500 760 200"
    adb_command(cmd)

def tap_screen(x, y):
    """Executes an ADB tap command at the given coordinates."""
    print(f"  -> TAP at ({x}, {y})")
    cmd = f"adb shell input tap {x} {y}"
    adb_command(cmd)