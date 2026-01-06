🎭 Real-Time Facial Expression & Emotion Detection
This project performs real-time facial expression analysis using a webcam and detects basic emotions based on facial landmarks extracted with MediaPipe Face Mesh and OpenCV.
Detected emotions:
😊 Happy
😲 Surprised
😐 Neutral
🚀 Project Objective
The main goal of this project is to:
Detect facial landmarks in real time
Analyze eyebrow, eye, and mouth movements
Perform rule-based emotion classification
This project is suitable as a baseline system before moving to deep learning–based emotion recognition models.
🧠 Technologies Used
Python 3
OpenCV
MediaPipe Face Mesh
NumPy
📷 How It Works
Captures video input from the webcam
Extracts facial landmarks using MediaPipe Face Mesh
Measures key facial distances:
Eyebrow–eye distance → surprise
Mouth width → happiness
Compares measurements with predefined thresholds
Displays the detected emotion on the screen
📌 Facial Landmark Points Used
Facial Region	Landmark ID
Eyebrow	65
Eye	159
Mouth (Left)	61
Mouth (Right)	291
🎯 Emotion Detection Logic
If eyebrow–eye distance > 15  → Surprised
If mouth width > 50           → Happy
Else                          → Neutral
⚠️ Threshold values may vary depending on camera distance and individual facial structure.
⚙️ Installation
Install the required dependencies:
pip install opencv-python mediapipe numpy
▶️ Usage
Run the Python script:
python emotion_detection.py
Press Q to exit the application.
🖥️ Output
Face Mesh visualization on detected face
Real-time emotion label displayed on the screen:
Emotion: Happy
⚠️ Limitations
Rule-based (no machine learning or deep learning used)
Sensitive to lighting conditions and camera angle
Limited emotion categories
🔧 Future Improvements
🔹 Add more emotion classes (Sad, Angry, Fear, etc.)
🔹 Personal calibration system
🔹 Deep learning–based emotion classification (CNN)
🔹 Performance optimization (FPS)
🔹 Dataset-based model training
👩‍💻 Developer
Dilara Karataş
Computer Engineering
Computer Vision & Artificial Intelligence
