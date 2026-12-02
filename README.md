# YOLOv8 Object Detection Using Laptop Camera
## Name: SAFIRA BARVEEN S
## REG NO: 212224230235

## Aim

To access the **laptop camera**, capture an image, and detect objects using **YOLOv8**.

## Requirements

* Anaconda
* Jupyter Notebook
* Laptop Camera

## Steps

1. Open **Jupyter Notebook** using Anaconda.
2. Access your **laptop camera** using OpenCV.
3. Wait for **5 seconds** and capture an image.
4. Display the captured image.
5. Apply **YOLOv8 object detection**.
6. Display the detected image with **bounding boxes and labels**.

## Algorithm

```text
Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Display Detected Objects
```


## GitHub Reference
https://github.com/ultralytics/ultralytics
**Platform:** Anaconda + Jupyter Notebook only.

## Program:


```

import cv2
from ultralytics import YOLO

# Step 1: Load YOLO model
model = YOLO("yolov8n.pt")

# Step 2: Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: Could not open webcam.")

else:
    print("Webcam opened successfully!")

    try:
        while True:

            # Capture frame
            ret, frame = cap.read()

            if not ret:
                print("Failed to capture frame")
                break

            # Perform object detection
            results = model(
                frame,
                conf=0.60,
                verbose=False
            )

            # Draw detection boxes
            annotated_frame = results[0].plot()

            # Display webcam output
            cv2.imshow(
                "Real-Time Object Detection",
                annotated_frame
            )

            # Press Q to stop
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        # Release webcam
        cap.release()
        cv2.destroyAllWindows()

        print("Webcam released successfully!")

```

## Output:
<img width="748" height="575" alt="image" src="https://github.com/user-attachments/assets/ecf12561-9cd4-4f33-b5d0-cabc7df8788e" />

