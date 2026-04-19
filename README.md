# Medicinal Plant Detection System

This project is a computer vision application that detects specific medicinal plants (Aloe Vera, Neem, and Tulsi) in real-time using a laptop or USB webcam. It uses a custom-trained YOLOv8 model for real-time inference and a pre-trained fallback model to catch general "potted plants" or leaves if the specific target plants are not detected with high confidence.

## Features

- **Live Camera Feed**: Continuously streams from the default webcam.
- **On-Demand Capture**: Press `c` to capture a frame and run inference.
- **Custom Medicinal Plant Detection**: Specifically trained to detect Aloe Vera, Neem, and Tulsi.
- **Fallback Plant Detection**: If no specific medicinal plant is detected, checks for general plants/leaves using the standard COCO YOLOv8 model.
- **Visual Output**: Displays the captured frame with bounding boxes and confidence scores.

## Requirements

The core dependencies are listed in `requirements.txt`:

- `ultralytics==8.3.0`
- `opencv-python`
- `numpy`
- `matplotlib`
- `pyyaml`
- `tqdm`
- `pillow`

To install dependencies, run:
```bash
pip install -r requirements.txt
```

## Usage

1. Activate your virtual environment (if you are using one, e.g., `.venv`).
2. Ensure you have the custom model weights located at `runs\detect\train9\weights\best.pt`.
3. Run the main script:
```bash
python main.py
```
4. When the camera window opens:
   - Press **`c`** to capture an image and analyze it for plants.
   - Press **`q`** to quit the application.
   - When a detection result is shown, press **any key** inside the result window to resume the live camera feed.

## Model Training

The custom medicinal plant model can be trained using `train.py`. The training configuration points to `Dataset/data.yaml` and is set to train for 40 epochs.

```bash
python train.py
```
