"""
Eye Gaze Tracking Module
Monitors eye direction using MediaPipe Face Mesh
Detects: Looking Left, Right, Up, Down
"""

import cv2
import numpy as np


class EyeTracker:
    def __init__(self, 
                 look_away_threshold=0.35,
                 vertical_threshold=0.28):
        """
        Initialize eye tracker with MediaPipe Face Mesh.
        look_away_threshold: horizontal ratio threshold for left/right gaze
        vertical_threshold: vertical ratio threshold for up/down gaze
        """
        self.look_away_threshold = look_away_threshold
        self.vertical_threshold = vertical_threshold
        self.mp_face_mesh = None
        self.face_mesh = None
        self._load_model()

        # MediaPipe landmark indices for eyes
        # Left eye (from camera perspective = right eye of person)
        self.LEFT_EYE_IRIS = [474, 475, 476, 477]
        self.RIGHT_EYE_IRIS = [469, 470, 471, 472]
        self.LEFT_EYE_OUTER = [33, 133]   # left corner, right corner of left eye
        self.RIGHT_EYE_OUTER = [362, 263]  # same for right eye
        self.LEFT_EYE_TOP_BOTTOM = [159, 145]
        self.RIGHT_EYE_TOP_BOTTOM = [386, 374]

    def _load_model(self):
        """Load MediaPipe Face Mesh (compatible with mediapipe 0.10+)."""
        try:
            import mediapipe as mp

            # mediapipe 0.10+ moved solutions to mediapipe.python.solutions
            try:
                face_mesh_module = mp.solutions.face_mesh
            except AttributeError:
                from mediapipe.python import solutions
                face_mesh_module = solutions.face_mesh

            self.mp_face_mesh = face_mesh_module
            self.face_mesh = face_mesh_module.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            print("[EyeTracker] MediaPipe Face Mesh loaded successfully.")
        except Exception as e:
            print(f"[EyeTracker] Could not load MediaPipe: {e}")
            self.face_mesh = None

    def _get_iris_ratio(self, landmarks, eye_outer_pts, iris_pts, frame_w, frame_h):
        """
        Calculate horizontal iris position ratio.
        0 = far left, 0.5 = center, 1 = far right
        """
        left_pt = landmarks[eye_outer_pts[0]]
        right_pt = landmarks[eye_outer_pts[1]]

        iris_pts_coords = [landmarks[i] for i in iris_pts]
        iris_center_x = np.mean([p.x for p in iris_pts_coords])
        iris_center_y = np.mean([p.y for p in iris_pts_coords])

        eye_width = right_pt.x - left_pt.x
        if eye_width == 0:
            return 0.5, 0.5

        horiz_ratio = (iris_center_x - left_pt.x) / eye_width

        # Vertical ratio
        top_pt = landmarks[self.LEFT_EYE_TOP_BOTTOM[0]]
        bot_pt = landmarks[self.LEFT_EYE_TOP_BOTTOM[1]]
        eye_height = bot_pt.y - top_pt.y
        vert_ratio = (iris_center_y - top_pt.y) / eye_height if eye_height != 0 else 0.5

        return horiz_ratio, vert_ratio

    def analyze_gaze(self, frame):
        """
        Analyze gaze direction from frame.
        Returns: (gaze_direction, annotated_frame, gaze_data)
        gaze_direction: 'CENTER', 'LEFT', 'RIGHT', 'UP', 'DOWN', 'NO_FACE'
        """
        annotated = frame.copy()
        gaze_data = {}

        if self.face_mesh is None:
            return "NO_TRACKER", annotated, gaze_data

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return "NO_FACE", annotated, gaze_data

        h, w = frame.shape[:2]
        face_landmarks = results.multi_face_landmarks[0].landmark

        # Compute iris ratios
        try:
            left_h, left_v = self._get_iris_ratio(
                face_landmarks, self.LEFT_EYE_OUTER, self.LEFT_EYE_IRIS, w, h)
            right_h, right_v = self._get_iris_ratio(
                face_landmarks, self.RIGHT_EYE_OUTER, self.RIGHT_EYE_IRIS, w, h)

            avg_h = (left_h + right_h) / 2
            avg_v = (left_v + right_v) / 2

            gaze_data = {
                "left_h": left_h, "left_v": left_v,
                "right_h": right_h, "right_v": right_v,
                "avg_h": avg_h, "avg_v": avg_v
            }

            # Determine direction
            if avg_h < self.look_away_threshold:
                direction = "RIGHT"   # person looking to their right = our left
            elif avg_h > (1 - self.look_away_threshold):
                direction = "LEFT"
            elif avg_v < self.vertical_threshold:
                direction = "UP"
            elif avg_v > (1 - self.vertical_threshold):
                direction = "DOWN"
            else:
                direction = "CENTER"

            # Draw iris points
            for idx in self.LEFT_EYE_IRIS + self.RIGHT_EYE_IRIS:
                lm = face_landmarks[idx]
                px, py = int(lm.x * w), int(lm.y * h)
                cv2.circle(annotated, (px, py), 2, (0, 255, 255), -1)

            # Draw gaze direction overlay
            color = (0, 255, 0) if direction == "CENTER" else (0, 165, 255)
            cv2.putText(annotated, f"Gaze: {direction}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Draw ratio bars
            bar_x, bar_y = w - 120, 20
            cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + 100, bar_y + 10),
                          (50, 50, 50), -1)
            cv2.rectangle(annotated, (bar_x, bar_y),
                          (bar_x + int(avg_h * 100), bar_y + 10), (0, 255, 255), -1)
            cv2.putText(annotated, "H", (bar_x - 15, bar_y + 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

            return direction, annotated, gaze_data

        except Exception as e:
            return "ERROR", annotated, gaze_data

    def get_alert(self, direction):
        """
        Return alert level for gaze direction.
        """
        if direction == "CENTER":
            return None, "normal"
        elif direction == "NO_FACE":
            return "Candidate not visible", "warning"
        elif direction in ("LEFT", "RIGHT"):
            return f"Candidate looking {direction}", "medium_alert"
        elif direction in ("UP", "DOWN"):
            return f"Candidate looking {direction}", "medium_alert"
        return None, "normal"

    def __del__(self):
        if self.face_mesh:
            self.face_mesh.close()
