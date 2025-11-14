# Android AI Bot (Motion Detector & State Machine)
 
## 🤖 Project Overview
This Python bot plays a casual Android game by analyzing screen input (screenshots) and sending commands (taps/swipes) via ADB (Android Debug Bridge). It uses OpenCV for computer vision, template matching for state management, and motion detection for real-time gameplay.

## ✨ Features
* **State-Agnostic Screen Detection:** Seamlessly handles Start, Game Over, and interstitial screens (banners/ads) regardless of the game state.
* **Dynamic Rock Avoidance (V2):** Uses predictive tracking and proportional movement (not fixed steps) to rapidly dodge high-priority rocks.
* **Ad/Play Store Escape:** Automatically detects when an external app (like the Play Store) is launched and presses the system back button to return to the game.

## ⚙️ Setup and Installation

### 1. Requirements
* Python 3.x
* ADB (Android Debug Bridge) installed and added to your system PATH.
* An Android emulator or physical device with USB debugging enabled.
 
### 2. Install Python Dependencies
In your project directory, run:
```bash
pip install -r requirements.txt