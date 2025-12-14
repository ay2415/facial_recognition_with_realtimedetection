import cv2
import numpy as np
import face_recognition
from picamera2 import Picamera2
import pickle
import time
import matplotlib
matplotlib.use("Agg")        
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import csv
import os


with open("encodings.pickle", "rb") as f:
    data = pickle.loads(f.read())

known_enc = data["encodings"]
known_names = data["names"]

weights = "yolov3-tiny.weights"
config = "yolov3-tiny.cfg"
names = "coco.names"

with open(names, "r") as f:
    CLASSES = [line.strip() for line in f.readlines()]

net = cv2.dnn.readNetFromDarknet(config, weights)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

layer_names = net.getLayerNames()
layer_ids = net.getUnconnectedOutLayers().flatten()
output_layers = [layer_names[i - 1] for i in layer_ids]


COLOR_FACE = (0, 255, 255)
COLOR_NAME_BG = (0, 0, 0)
COLOR_YOLO = (0, 128, 255)


picam2 = Picamera2()

picam2.configure(
    picam2.create_preview_configuration(
        main={"size": (640, 480), "format": "XRGB8888"},
        controls={"FrameRate": 30}   
    )
)

picam2.start()
picam2.set_controls({"ExposureTime": 5000})

time.sleep(1)

print("FAST Combined Detection Running for 20 seconds...")


FACE_SCALE = 2
FACE_THRESH = 0.48
YOLO_FREQ = 3
yolo_counter = 0

yolo_boxes = []
yolo_ids = []
yolo_confs = []


detection_log = []
start_time = time.time()
duration = 20


os.makedirs("opvideo", exist_ok=True)

fourcc = cv2.VideoWriter_fourcc(*"XVID")
video_writer = cv2.VideoWriter("opvideo/output_recording.avi", fourcc, 50.0, (640, 480))

if not video_writer.isOpened():
    raise Exception("VideoWriter failed to open. Check permissions or path.")

cv2.namedWindow("FAST Face + Object Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("FAST Face + Object Detection", 1280, 720)


while True:

    elapsed = time.time() - start_time
    if elapsed >= duration:
        print("20 seconds completed.")
        break

    frame = picam2.capture_array()

    if frame is None:
        print("Frame capture failed!")
        continue

    if frame.shape[2] == 4:
        frame = frame[:, :, :3]

    frame = np.ascontiguousarray(frame)


    small = cv2.resize(frame, (0, 0), fx=1/FACE_SCALE, fy=1/FACE_SCALE)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_small, model="hog")
    face_encs = face_recognition.face_encodings(rgb_small, face_locations)

    names_found = []

    for enc in face_encs:
        dists = face_recognition.face_distance(known_enc, enc)
        idx = np.argmin(dists)
        dist = dists[idx]

        if dist < FACE_THRESH:
            label = known_names[idx]
            conf = 1 - dist
            disp_name = f"{label} ({conf*100:.1f}%)"
        else:
            label = "Unknown"
            conf = 0
            disp_name = "Unknown"

        names_found.append(disp_name)

        detection_log.append({
            "time": elapsed,
            "name": label,
            "confidence": float(conf)
        })

    for (top, right, bottom, left), text in zip(face_locations, names_found):
        top *= FACE_SCALE
        right *= FACE_SCALE
        bottom *= FACE_SCALE
        left *= FACE_SCALE

        cv2.rectangle(frame, (left, top), (right, bottom), COLOR_FACE, 3)

        cv2.putText(frame, text, (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_NAME_BG, 4)   
        cv2.putText(frame, text, (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_FACE, 2)      
    
    yolo_counter += 1
    if yolo_counter >= YOLO_FREQ:
        yolo_counter = 0
        H, W = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416),
                                     swapRB=True, crop=False)
        net.setInput(blob)
        outs = net.forward(output_layers)

        boxes, confs, class_ids = [], [], []

        for out in outs:
            for det in out:
                scores = det[5:]
                cid = np.argmax(scores)
                conf = scores[cid]

                if conf > 0.30:
                    cx, cy, w, h = det[:4] * np.array([W, H, W, H])
                    x = int(cx - w/2)
                    y = int(cy - h/2)

                    boxes.append([x, y, int(w), int(h)])
                    confs.append(float(conf))
                    class_ids.append(cid)

        idxs = cv2.dnn.NMSBoxes(boxes, confs, 0.45, 0.35)

        yolo_boxes, yolo_ids, yolo_confs = [], [], []

        if len(idxs) > 0:
            for i in idxs.flatten():
                yolo_boxes.append(boxes[i])
                yolo_ids.append(class_ids[i])
                yolo_confs.append(confs[i])

                detection_log.append({
                    "time": elapsed,
                    "name": CLASSES[class_ids[i]],
                    "confidence": float(confs[i])
                })

    for (x, y, w, h), cid, conf in zip(yolo_boxes, yolo_ids, yolo_confs):
        cv2.rectangle(frame, (x, y), (x+w, y+h), COLOR_YOLO, 3)

        label_text = f"{CLASSES[cid]} ({conf:.2f})"

        cv2.putText(frame, label_text, (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_NAME_BG, 4)

        cv2.putText(frame, label_text, (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_YOLO, 2)

    video_writer.write(frame)       

    cv2.imshow("FAST Face + Object Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Quit manually.")
        break


cv2.destroyAllWindows()
picam2.stop()
video_writer.release()

with open("opvideo/events.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["time", "name", "confidence"])
    for l in detection_log:
        writer.writerow([l["time"], l["name"], l["confidence"]])


unique_names = sorted(list(set([l["name"] for l in detection_log])))
colors = plt.cm.tab10(np.linspace(0, 1, len(unique_names)))
name_to_color = dict(zip(unique_names, colors))

plt.figure(figsize=(14, 8))

for l in detection_log:
    plt.scatter(l["time"], l["confidence"],
                s=50, color=name_to_color[l["name"]], alpha=0.85)

patches = [Patch(color=name_to_color[n], label=n) for n in unique_names]
plt.legend(handles=patches,
           bbox_to_anchor=(1.03, 1),
           loc="upper left",
           title="Detected People / Objects")

plt.title("Detection Timeline with Confidence Levels", fontsize=16)
plt.xlabel("Time (seconds)", fontsize=14)
plt.ylabel("Confidence", fontsize=14)
plt.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig("opvideo/detection_plot.png", dpi=300)

