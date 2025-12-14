Real-Time Face Recognition and Object Detection on Raspberry Pi

Overview
This project is a real-time computer vision system built using a Raspberry Pi 4 and the PiCamera2 module. The system can detect people and common objects in a live camera feed and display their names or labels along with confidence values.

The project combines face recognition to identify known people and YOLOv3-Tiny for object detection. OpenCV is used for image processing, drawing bounding boxes, and saving output videos. During execution, the system runs for a fixed duration, records detections, saves a video, logs detection data to a CSV file, and generates a confidence-over-time plot.



Why YOLOv3-Tiny Was Chosen
YOLOv3-Tiny was selected because this project runs entirely on a Raspberry Pi, which has limited CPU and memory resources.

YOLOv3-Tiny offers:
- Faster inference on CPU-only devices
- Lower memory usage compared to full YOLO models
- Reasonable detection accuracy for common objects
- Stable real-time performance on Raspberry Pi

Heavier YOLO versions were tested but resulted in very low frame rates. YOLOv3-Tiny provided the best balance between speed and accuracy for this hardware.



Features
- Real-time detection of multiple people and objects
- Face recognition with name display
- Confidence values shown on bounding boxes
- Automatic video recording of detections
- Detection logs saved as a CSV file
- Confidence vs time plot generation
- Works under different lighting conditions



Requirements

Hardware
- Raspberry Pi 4
- PiCamera2 module
- MicroSD card with Raspberry Pi OS

Software
- Python 3
- OpenCV
- face_recognition
- Picamera2
- NumPy
- Matplotlib



How to Run the Project

1. Clone the repository:
```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

2. Place the following files in the project directory:
- `yolov3-tiny.weights`
- `yolov3-tiny.cfg`
- `coco.names`

3. Run the main script:
```bash
python3 combined_face_yolo.py
```

The system will start the camera, perform detection in real time, and stop automatically after the configured duration.



Face Recognition Setup

Before running detection, face data must be prepared.

Taking Pictures for Face Training

1. Create a folder to store face images:
```bash
mkdir dataset
```

2. Inside the dataset folder, create a folder for each person using their name:
```bash
mkdir dataset/Aashrith
mkdir dataset/Friend1
```

3. Run a simple capture script to take pictures using the Pi camera:
```bash
python3 capture_faces.py
```

This script will:
- Turn on the camera
- Capture multiple images
- Save them inside the selected person's folder

Images will be saved automatically as:
```text
img_1.jpg, img_2.jpg, img_3.jpg ...
```

Changing the Person Name

The name shown during detection comes from the **folder name** used during training.



If you want to change the name:
1. Rename the folder
```bash
mv dataset/Aashrith dataset/Aashrith_Sai
```
2. Regenerate the encodings file

 Generating Face Encodings

After capturing images, generate the encodings file:
```bash
python3 encode_faces.py
```

This will create:
```text
encodings.pickle
```

During runtime:
- Detected faces are compared with stored encodings
- If a match is found, the person’s name is displayed
- If no match is found, the face is labeled as "Unknown"



Output Files

After execution, the following files are generated:
- `output_recording.avi` – recorded detection video
- `events.csv` – detection log containing time, label, and confidence
- `detection_plot.png` – confidence vs time plot









