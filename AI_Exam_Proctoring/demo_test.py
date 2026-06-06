"""
Demo / Quick Test Script
Tests all modules without requiring a live webcam.
Run: python demo_test.py
"""

import sys
import os
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(__file__))

print("=" * 60)
print("  AI Exam Proctoring System — Module Test")
print("=" * 60)

# ── 1. Database / Attendance ──────────────────────────────────
print("\n[1] Testing Database / Attendance Module...")
from modules.attendance import initialize_database, start_session, end_session, log_alert, get_all_sessions

initialize_database()
session_id = start_session("Test Student", "TS001", "Demo Exam")
print(f"    ✅ Session created: ID = {session_id}")

log_alert(session_id, "phone_detected", "high_alert", "Test phone detection event")
log_alert(session_id, "eye_movement", "medium_alert", "Test gaze deviation")
print("    ✅ Alert events logged")


# ── 2. Report Module ──────────────────────────────────────────
print("\n[2] Testing Report Module...")
from modules.report import calculate_integrity_score, generate_text_report, get_integrity_grade
from modules.attendance import get_session_summary

score = calculate_integrity_score(phone_count=2, multiple_person_count=1,
                                   eye_movement_count=5, absence_count=0)
grade, emoji = get_integrity_grade(score)
print(f"    ✅ Integrity Score: {score} | Grade: {grade} {emoji}")

session_data = get_session_summary(session_id)
report_text = generate_text_report(session_data)
print("    ✅ Text report generated")
print(report_text[:500] + "...\n[truncated]")


# ── 3. Face Detection ─────────────────────────────────────────
print("\n[3] Testing Face Detector...")
try:
    from modules.face_detection import FaceDetector
    detector = FaceDetector(method="haar")
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    count, annotated, rects = detector.detect_faces(dummy_frame)
    print(f"    ✅ Face detector initialized. Detected {count} face(s) in random frame.")
except Exception as e:
    print(f"    ⚠️  Face detection: {e}")


# ── 4. Person Detection ───────────────────────────────────────
print("\n[4] Testing Person Detector...")
try:
    from modules.person_detection import PersonDetector
    pd = PersonDetector()
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    cnt, ann, boxes = pd.detect_persons(dummy)
    print(f"    ✅ Person detector initialized. Detected {cnt} person(s) in blank frame.")
except Exception as e:
    print(f"    ⚠️  Person detection: {e}")


# ── 5. Phone Detection ────────────────────────────────────────
print("\n[5] Testing Phone Detector...")
try:
    from modules.phone_detection import PhoneDetector
    phd = PhoneDetector()
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    objs, ann, suspicious = phd.detect_objects(dummy)
    print(f"    ✅ Phone detector initialized. {len(objs)} objects in blank frame.")
except Exception as e:
    print(f"    ⚠️  Phone detection: {e}")


# ── 6. Eye Tracker ────────────────────────────────────────────
print("\n[6] Testing Eye Tracker...")
try:
    from modules.eye_tracking import EyeTracker
    et = EyeTracker()
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    direction, ann, data = et.analyze_gaze(dummy)
    print(f"    ✅ Eye tracker initialized. Gaze direction on blank frame: {direction}")
except Exception as e:
    print(f"    ⚠️  Eye tracking: {e}")


# ── End session ───────────────────────────────────────────────
end_session(session_id, integrity_score=score)
print(f"\n[7] Session closed. Final score: {score}")

sessions = get_all_sessions()
print(f"\n[8] Total sessions in DB: {len(sessions)}")

print("\n" + "=" * 60)
print("  ✅ All tests complete!")
print("  Run:  streamlit run app.py")
print("=" * 60)
