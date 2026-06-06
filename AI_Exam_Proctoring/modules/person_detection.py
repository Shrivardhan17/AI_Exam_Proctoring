"""
Multiple Person Detection Module
Detects number of persons using YOLOv8
"""

import cv2
import numpy as np


class PersonDetector:
    def __init__(self, model_path="models/yolov8n.pt", conf_threshold=0.5):
        """
        Initialize person detector with YOLOv8.
        model_path: Path to YOLOv8 weights
        conf_threshold: Confidence threshold for detections
        """
        self.conf_threshold = conf_threshold
        self.model = None
        self._load_model(model_path)

    def _load_model(self, model_path):
        """Load YOLOv8 model."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            print(f"[PersonDetector] YOLOv8 model loaded from {model_path}")
        except Exception as e:
            print(f"[PersonDetector] Could not load model: {e}")
            self.model = None

    def detect_persons(self, frame):
        """
        Detect persons in frame.
        Returns: (person_count, annotated_frame, person_boxes)
        """
        annotated = frame.copy()
        person_boxes = []

        if self.model is None:
            # Fallback: use HOG person detector
            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            persons, weights = hog.detectMultiScale(gray, winStride=(8, 8),
                                                     padding=(4, 4), scale=1.05)
            for (x, y, w, h) in persons:
                person_boxes.append((x, y, w, h))
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 100, 0), 2)
                cv2.putText(annotated, "Person", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)
        else:
            results = self.model(frame, verbose=False, conf=self.conf_threshold,
                                 classes=[0])  # class 0 = person in COCO
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    person_boxes.append((x1, y1, x2 - x1, y2 - y1))
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 100, 0), 2)
                    cv2.putText(annotated, f"Person {conf:.2f}",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)

        person_count = len(person_boxes)
        return person_count, annotated, person_boxes

    def get_status(self, person_count):
        """
        Return status based on person count.
        """
        if person_count == 0:
            return "NO_PERSON", "warning"
        elif person_count == 1:
            return "NORMAL", "normal"
        else:
            return "MULTIPLE_PERSONS", "alert"
