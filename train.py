from ultralytics import YOLO

model = YOLO("yolov8s.pt")

model.train(
    data="Dataset/data.yaml",
    epochs=40,
    imgsz=640,
    batch=8
)