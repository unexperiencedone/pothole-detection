# Cell 1: !pip install ultralytics

from google.colab import drive
drive.mount('/content/drive')

# Cell 2: train.py
from ultralytics import YOLO

# change this path if CPU-only. Use device=0 for GPU.
model = YOLO('yolov8n.pt')  # yolov8n = nano; switch to yolov8s / yolov8m for better accuracy

# Train - adjust epochs/batch to your machine
model.train(data='/content/drive/MyDrive/Pothole.v1-raw.yolov8/data.yaml', epochs=50, imgsz=640, batch=16, device=0, name='pothole_yolov8n')

# Cell 3: Inference using the trained model
from ultralytics import YOLO

# Load your trained model
model = YOLO("runs/detect/pothole_yolov8n2/weights/best.pt")

# Run detection on video
model.predict(
    source="video_name",   # your video file
    save=True,           # saves output automatically
    conf=0.25,           # confidence threshold, lower to detect more
    show=False           # set True if you want live preview
)

# Your training will finish → best.pt
# Run the 7-line script above → detects potholes in any video
# Output saved in runs/detect/predict/