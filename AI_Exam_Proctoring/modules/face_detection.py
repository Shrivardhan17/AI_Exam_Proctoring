"""
Face Detection Module
Detects candidate presence using OpenCV + Haar Cascade / YOLOv8
"""

import cv2
import numpy as np


class FaceDetector:
    def __init__(self, method="haar"):
        """
        Initialize face detector.
        method: 'haar' for Haar Cascade, 'yolo' for YOLOv8
        """
        self.method = method
        self.haar_cascade = None
        self.yolo_model = None
        self._load_model()

    def _load_model(self):
        """Load the appropriate face detection model."""
        if self.method == "haar":
            self.haar_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
        elif self.method == "yolo":
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO("yolov8n-face.pt")
            except Exception as e:
                print(f"YOLOv8 face model not found, falling back to Haar: {e}")
                self.method = "haar"
                self.haar_cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )

    def detect_faces(self, frame):
        """
        Detect faces in frame.
        Returns: (face_count, annotated_frame, face_rects)
        """
        annotated = frame.copy()
        face_rects = []

        if self.method == "haar" and self.haar_cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.haar_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60)
            )
            for (x, y, w, h) in faces:
                face_rects.append((x, y, w, h))
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(annotated, "Face", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        elif self.method == "yolo" and self.yolo_model is not None:
            results = self.yolo_model(frame, verbose=False)
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    face_rects.append((x1, y1, x2 - x1, y2 - y1))
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated, "Face", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        face_count = len(face_rects)
        return face_count, annotated, face_rects

    def get_status(self, face_count):
        """
        Return status string based on face count.
        """
        if face_count == 0:
            return "ABSENT", "warning"
        elif face_count == 1:
            return "PRESENT", "normal"
        else:
            return "MULTIPLE_FACES", "alert"
