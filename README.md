# AI Fitness Tracker

Real-time exercise tracking system using OpenCV and MediaPipe. It tracks human body posture angles and counts exercise reps across 6 different exercises with accurate results.

## Features
- Real-time pose detection using MediaPipe
- Automatic rep counting for 6 exercises
- Posture angle tracking for form feedback

## Requirements
- Python 3.9–3.11
- OpenCV
- MediaPipe 0.10.14 (newer MediaPipe versions removed the legacy `solutions` API this project depends on)

## Installation
```bash
pip install -r requirements.txt
```

## Usage

1. Open a terminal in the project folder:
```bash
cd "OneDrive\Desktop\Projects using Python"
```

2. Activate the virtual environment:
```bash
venv\Scripts\activate
```
You should see `(venv)` appear at the start of your prompt — this confirms you're using the correct Python environment with MediaPipe 0.10.14 installed.

3. Run the script:
```bash
python "AI Fitness Tracker.py"
```

**Note:** Running the script without activating the virtual environment will cause `ModuleNotFoundError: No module named 'mediapipe'`, since the system Python doesn't have the pinned dependencies installed.

## License
This project is licensed under the MIT License.
