"""
Mobile Phone Detection Module
Detects mobile phones, laptops, tablets using YOLOv8
"""

import cv2
import numpy as np


# COCO class IDs for suspicious objects
SUSPICIOUS_CLASSES = {
    67: "cell phone",
    63: "laptop",
    73: "book",
    74: "clock",
    76: "scissors",
    84: "book",
}

# High-priority suspicious items
HIGH_ALERT_CLASSES = {67: "cell phone", 63: "laptop"}


class PhoneDetector:
    def __init__(self, model_path="models/yolov8n.pt", conf_threshold=0.45):
        """
        Initialize phone/object detector with YOLOv8.
        """
        self.conf_threshold = conf_threshold
        self.model = None
        self._load_model(model_path)

    def _load_model(self, model_path):
        """Load YOLOv8 model."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            print(f"[PhoneDetector] YOLOv8 model loaded from {model_path}")
        except Exception as e:
            print(f"[PhoneDetector] Could not load model: {e}")
            self.model = None

    def detect_objects(self, frame):
        """
        Detect suspicious objects in frame.
        Returns: (detected_objects, annotated_frame, is_suspicious)
        detected_objects: list of dicts with {class_name, confidence, bbox}
        """
        annotated = frame.copy()
        detected_objects = []
        is_suspicious = False

        if self.model is None:
            return detected_objects, annotated, is_suspicious

        results = self.model(frame, verbose=False, conf=self.conf_threshold)

        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id in SUSPICIOUS_CLASSES:
                    conf = float(box.conf[0])
                    class_name = SUSPICIOUS_CLASSES[cls_id]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    detected_objects.append({
                        "class_id": cls_id,
                        "class_name": class_name,
                        "confidence": conf,
                        "bbox": (x1, y1, x2, y2),
                        "high_alert": cls_id in HIGH_ALERT_CLASSES
                    })

                    # Color: red for high alert, orange for medium
                    color = (0, 0, 255) if cls_id in HIGH_ALERT_CLASSES else (0, 165, 255)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    label = f"{class_name} {conf:.2f}"
                    cv2.putText(annotated, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

                    if cls_id in HIGH_ALERT_CLASSES:
                        is_suspicious = True

        return detected_objects, annotated, is_suspicious

    def get_alert_message(self, detected_objects):
        """
        Generate alert message from detected objects.
        """
        if not detected_objects:
            return None, "normal"

        high_alert_items = [obj["class_name"] for obj in detected_objects if obj["high_alert"]]
        medium_alert_items = [obj["class_name"] for obj in detected_objects if not obj["high_alert"]]

        if high_alert_items:
            return f"MALPRACTICE DETECTED: {', '.join(set(high_alert_items))}", "high_alert"
        elif medium_alert_items:
            return f"Suspicious object: {', '.join(set(medium_alert_items))}", "medium_alert"
        return None, "normal"
