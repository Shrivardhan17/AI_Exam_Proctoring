"""
AI-Based Online Examination Proctoring System
Main Streamlit Application
"""

import streamlit as st
import cv2
import numpy as np
import time
import os
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from modules.face_detection import FaceDetector
from modules.person_detection import PersonDetector
from modules.phone_detection import PhoneDetector
from modules.eye_tracking import EyeTracker
from modules import attendance
from modules.report import (calculate_integrity_score, generate_text_report,
                              save_report, generate_pdf_report, get_integrity_grade)

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Exam Proctoring System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background-color: #0d1117 !important;
    font-family: 'Space Grotesk', sans-serif;
    color: #e6edf3;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #0d1117 100%) !important;
    border-right: 1px solid #30363d !important;
}

[data-testid="stSidebar"] * { color: #e6edf3 !important; }

h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; font-weight: 700; }

.stButton > button {
    background: linear-gradient(135deg, #238636 0%, #2ea043 100%);
    color: white; border: none; border-radius: 8px;
    font-family: 'Space Grotesk', sans-serif; font-weight: 600;
    padding: 0.5rem 1.5rem; width: 100%; transition: all 0.2s;
}
.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 12px rgba(35,134,54,0.4); }

.stop-btn > button {
    background: linear-gradient(135deg, #da3633 0%, #f85149 100%) !important;
}

/* Alert cards */
.alert-card {
    padding: 12px 16px; border-radius: 8px; margin: 4px 0;
    font-family: 'JetBrains Mono', monospace; font-size: 0.82rem;
    border-left: 4px solid;
}
.alert-high { background: rgba(218,54,51,0.15); border-color: #f85149; color: #ff7b72; }
.alert-medium { background: rgba(210,153,34,0.15); border-color: #d29922; color: #e3b341; }
.alert-warning { background: rgba(31,111,235,0.15); border-color: #388bfd; color: #79c0ff; }
.alert-normal { background: rgba(63,185,80,0.1); border-color: #3fb950; color: #56d364; }

/* Status badges */
.badge {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 0.75rem; font-weight: 600; font-family: 'JetBrains Mono', monospace;
}
.badge-green { background: rgba(63,185,80,0.2); color: #3fb950; border: 1px solid #3fb950; }
.badge-red { background: rgba(248,81,73,0.2); color: #f85149; border: 1px solid #f85149; }
.badge-yellow { background: rgba(210,153,34,0.2); color: #d29922; border: 1px solid #d29922; }
.badge-blue { background: rgba(56,139,253,0.2); color: #388bfd; border: 1px solid #388bfd; }

/* Score display */
.score-display {
    text-align: center; padding: 20px;
    background: #161b22; border-radius: 12px;
    border: 1px solid #30363d;
}
.score-number {
    font-size: 3.5rem; font-weight: 700; font-family: 'JetBrains Mono', monospace;
    line-height: 1;
}

/* Stats cards */
.stat-card {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 10px; padding: 16px; text-align: center;
}
.stat-number { font-size: 2rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }
.stat-label { font-size: 0.75rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.05em; }

[data-testid="stMetric"] {
    background: #161b22 !important; border: 1px solid #30363d !important;
    border-radius: 10px !important; padding: 12px 16px !important;
}

[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace !important; color: #e6edf3 !important; }
[data-testid="stMetricLabel"] { color: #8b949e !important; }

.stSelectbox > div > div { background: #161b22 !important; border-color: #30363d !important; }
.stTextInput > div > div { background: #161b22 !important; border-color: #30363d !important; }
input, select, textarea { color: #e6edf3 !important; }

.section-header {
    font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.1em;
    color: #8b949e; margin-bottom: 8px; font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Session State Initialization
# ─────────────────────────────────────────────
def init_state():
    defaults = {
        "proctoring_active": False,
        "session_id": None,
        "student_name": "",
        "student_id": "",
        "exam_name": "",
        "start_time": None,
        "detectors_loaded": False,
        "face_detector": None,
        "person_detector": None,
        "phone_detector": None,
        "eye_tracker": None,
        "alert_log": [],
        "stats": {
            "phone_count": 0,
            "multi_person_count": 0,
            "eye_movement_count": 0,
            "absence_count": 0,
        },
        "integrity_score": 100.0,
        "exam_terminated_reason": None,
        "last_alert_time": {},
        "frame_count": 0,
        "screenshot_count": 0,
        "current_status": {
            "face": "Initializing...",
            "person": "Initializing...",
            "phone": "Initializing...",
            "gaze": "Initializing...",
        }
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────
EVIDENCE_DIR = os.path.join(os.path.dirname(__file__), "evidence")
os.makedirs(EVIDENCE_DIR, exist_ok=True)

def save_screenshot(frame, event_type):
    """Save evidence screenshot."""
    safe_type = event_type.replace(" ", "_").lower()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{safe_type}_{timestamp}.jpg"
    path = os.path.join(EVIDENCE_DIR, filename)
    cv2.imwrite(path, frame)
    st.session_state.screenshot_count += 1
    return path

def add_alert(alert_type, severity, description, session_id, screenshot_path=""):
    """Add alert to log and database."""
    now = datetime.now()
    alert = {
        "time": now.strftime("%H:%M:%S"),
        "type": alert_type,
        "severity": severity,
        "description": description,
    }
    st.session_state.alert_log.insert(0, alert)  # newest first
    if len(st.session_state.alert_log) > 100:
        st.session_state.alert_log = st.session_state.alert_log[:100]

    if session_id:
        attendance.log_alert(session_id, alert_type, severity, description, screenshot_path)

def should_alert(event_key, cooldown_seconds=3):
    """Rate-limit alerts to avoid spam."""
    now = time.time()
    last = st.session_state.last_alert_time.get(event_key, 0)
    if now - last > cooldown_seconds:
        st.session_state.last_alert_time[event_key] = now
        return True
    return False

def load_detectors():
    """Load all detection models."""
    with st.spinner("Loading AI models..."):
        st.session_state.face_detector = FaceDetector(method="haar")
        st.session_state.person_detector = PersonDetector()
        st.session_state.phone_detector = PhoneDetector()
        st.session_state.eye_tracker = EyeTracker()
        st.session_state.detectors_loaded = True

def recalculate_score():
    """Recalculate integrity score from current stats. Ends exam if score reaches 0."""
    s = st.session_state.stats
    score = calculate_integrity_score(
        s["phone_count"], s["multi_person_count"],
        s["eye_movement_count"], s["absence_count"]
    )
    score = max(0.0, score)  # Clamp to 0 minimum
    st.session_state.integrity_score = score
    if st.session_state.session_id:
        attendance.update_integrity_score(st.session_state.session_id, score)

    # Auto-terminate exam if integrity score reaches 0
    already_terminated = st.session_state.get("exam_terminated_reason") is not None
    if score <= 0 and st.session_state.proctoring_active and not already_terminated:
        add_alert(
            "exam_terminated", "high_alert",
            "🚨 Exam auto-terminated: Integrity score reached 0",
            st.session_state.session_id
        )
        attendance.end_session(st.session_state.session_id, 0.0)
        st.session_state.proctoring_active = False
        st.session_state.exam_terminated_reason = "Integrity score reached 0. Exam has been automatically terminated."

    return score

def process_frame(frame):
    """
    Run all detectors on a frame.
    Returns annotated frame + status dict.
    """
    statuses = {}
    annotated = frame.copy()
    session_id = st.session_state.session_id

    # ── Face Detection ──
    face_count, face_frame, _ = st.session_state.face_detector.detect_faces(frame)
    face_status, face_level = st.session_state.face_detector.get_status(face_count)
    statuses["face"] = face_status
    annotated = face_frame

    if face_status == "ABSENT":
        statuses["face"] = "⚠️ ABSENT"
        if should_alert("absence", 5):
            st.session_state.stats["absence_count"] += 1
            add_alert("absence", "warning", "Candidate not visible", session_id)

    elif face_status == "MULTIPLE_FACES":
        statuses["face"] = "🔴 MULTIPLE FACES"
        if should_alert("multi_face", 5):
            add_alert("multiple_faces", "high_alert", "Multiple faces detected", session_id)

    # ── Person Detection ──
    person_count, person_frame, _ = st.session_state.person_detector.detect_persons(frame)
    person_status, _ = st.session_state.person_detector.get_status(person_count)
    statuses["person"] = f"{person_count} person(s)"

    if person_status == "MULTIPLE_PERSONS":
        statuses["person"] = f"🔴 {person_count} PERSONS"
        if should_alert("multi_person", 5):
            st.session_state.stats["multi_person_count"] += 1
            path = save_screenshot(frame, "multiple_persons")
            add_alert("multiple_persons", "high_alert",
                       f"{person_count} persons detected", session_id, path)

    # ── Phone Detection ──
    objects, phone_frame, is_suspicious = st.session_state.phone_detector.detect_objects(frame)
    if objects:
        names = list(set(o["class_name"] for o in objects))
        statuses["phone"] = f"🔴 {', '.join(names)}"
        if should_alert("phone", 8):
            st.session_state.stats["phone_count"] += 1
            path = save_screenshot(frame, "phone_detected")
            add_alert("phone_detected", "high_alert",
                       f"Detected: {', '.join(names)}", session_id, path)
    else:
        statuses["phone"] = "✅ Clear"
    annotated = phone_frame

    # ── Eye Gaze Tracking ──
    gaze_dir, gaze_frame, gaze_data = st.session_state.eye_tracker.analyze_gaze(frame)
    statuses["gaze"] = gaze_dir
    annotated = gaze_frame

    if gaze_dir not in ("CENTER", "NO_TRACKER", "ERROR"):
        color = (0, 165, 255)
        cv2.putText(annotated, f"⚠ {gaze_dir}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if should_alert(f"gaze_{gaze_dir}", 4):
            st.session_state.stats["eye_movement_count"] += 1
            add_alert("eye_movement", "medium_alert",
                       f"Looking {gaze_dir}", session_id)

    # Add HUD overlay to frame
    _draw_hud(annotated, statuses, st.session_state.integrity_score)

    # Recalculate score periodically
    st.session_state.frame_count += 1
    if st.session_state.frame_count % 10 == 0:
        recalculate_score()

    return annotated, statuses

def _draw_hud(frame, statuses, score):
    """Draw heads-up display on frame."""
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (13, 17, 23), -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

    # Status text
    ts = datetime.now().strftime("%H:%M:%S")
    cv2.putText(frame, f"PROCTORING ACTIVE | {ts}", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (86, 211, 100), 2)

    # Score on right
    score_color = (86, 211, 100) if score >= 75 else \
                  (227, 179, 65) if score >= 50 else (248, 81, 73)
    cv2.putText(frame, f"Score: {score:.0f}", (w - 130, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, score_color, 2)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 AI Exam Proctoring")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🔴 Live Proctoring", "📋 Session History", "📊 Analytics", "ℹ️ About"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    if st.session_state.proctoring_active:
        elapsed = time.time() - st.session_state.start_time
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        st.markdown(f"""
        <div class='stat-card'>
            <div class='stat-number' style='color:#3fb950;font-size:1.5rem;'>{mins:02d}:{secs:02d}</div>
            <div class='stat-label'>Exam Duration</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("<div class='section-header'>System Status</div>", unsafe_allow_html=True)
    status_loaded = "🟢 Loaded" if st.session_state.detectors_loaded else "⚪ Not Loaded"
    status_session = "🟢 Active" if st.session_state.proctoring_active else "⚪ Inactive"
    st.markdown(f"**Models:** {status_loaded}")
    st.markdown(f"**Session:** {status_session}")

    if st.session_state.session_id:
        st.markdown(f"**Session ID:** `{st.session_state.session_id}`")
    if st.session_state.student_name:
        st.markdown(f"**Candidate:** {st.session_state.student_name}")


# ─────────────────────────────────────────────
# PAGE: LIVE PROCTORING
# ─────────────────────────────────────────────
if "Live" in page:
    st.markdown("# 🔴 Live Exam Proctoring")

    # ── Auto-termination banner ──
    if st.session_state.get("exam_terminated_reason"):
        st.error(f"🚨 **Exam Terminated Automatically**\n\n{st.session_state.exam_terminated_reason}")
        if st.button("✅ Dismiss & Start New Exam"):
            st.session_state.exam_terminated_reason = None
            st.rerun()

    # ── Setup Form ──
    if not st.session_state.proctoring_active:
        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("### Candidate Registration")
            c1, c2 = st.columns(2)
            with c1:
                name = st.text_input("Student Name *", value=st.session_state.student_name,
                                      placeholder="e.g. John Doe")
            with c2:
                sid = st.text_input("Student ID", value=st.session_state.student_id,
                                     placeholder="e.g. CS2021001")
            exam = st.text_input("Exam Name", value=st.session_state.exam_name,
                                  placeholder="e.g. Data Structures Final Exam")

            col_btn1, col_btn2 = st.columns(2)

            with col_btn1:
                if st.button("🔧 Load AI Models", use_container_width=True):
                    if not st.session_state.detectors_loaded:
                        load_detectors()
                        st.success("✅ All models loaded successfully!")
                    else:
                        st.info("Models already loaded.")

            with col_btn2:
                start_disabled = not (name and st.session_state.detectors_loaded)
                if st.button("▶️ Start Proctoring", use_container_width=True,
                              disabled=start_disabled):
                    st.session_state.student_name = name
                    st.session_state.student_id = sid
                    st.session_state.exam_name = exam or "Online Exam"
                    st.session_state.session_id = attendance.start_session(name, sid, exam or "Online Exam")
                    st.session_state.proctoring_active = True
                    st.session_state.start_time = time.time()
                    st.session_state.alert_log = []
                    st.session_state.stats = {
                        "phone_count": 0, "multi_person_count": 0,
                        "eye_movement_count": 0, "absence_count": 0
                    }
                    st.session_state.integrity_score = 100.0
                    st.session_state.exam_terminated_reason = None
                    st.session_state.frame_count = 0
                    st.rerun()

            if not name:
                st.caption("⚠️ Student name is required.")
            if not st.session_state.detectors_loaded:
                st.caption("⚠️ Please load AI models before starting.")

        with col2:
            st.markdown("### Quick Guide")
            st.info("""
**Before Starting:**
1. Load AI Models
2. Enter student details
3. Ensure webcam is available

**System Detects:**
- 👤 Candidate absence
- 👥 Multiple persons
- 📱 Mobile phone / laptop
- 👁️ Eye gaze deviation

**Alert Levels:**
- 🔴 High Alert
- 🟠 Medium Alert
- 🟡 Warning
""")

    # ── Active Proctoring ──
    else:
        # Stop button
        col_stop, col_score, col_time = st.columns([1, 1, 1])
        with col_stop:
            st.markdown('<div class="stop-btn">', unsafe_allow_html=True)
            if st.button("⏹️ End Exam & Generate Report", use_container_width=True):
                final_score = recalculate_score()
                attendance.end_session(st.session_state.session_id, final_score)
                st.session_state.proctoring_active = False
                st.session_state.last_generated_session = st.session_state.session_id
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        with col_score:
            score = st.session_state.integrity_score
            score_color = "#3fb950" if score >= 75 else "#d29922" if score >= 50 else "#f85149"
            st.markdown(f"""
            <div class='score-display'>
                <div class='section-label' style='color:#8b949e;font-size:0.7rem;text-transform:uppercase;'>Integrity Score</div>
                <div class='score-number' style='color:{score_color};'>{score:.0f}</div>
                <div style='color:#8b949e;font-size:0.75rem;'>/100</div>
            </div>
            """, unsafe_allow_html=True)

        with col_time:
            elapsed = int(time.time() - st.session_state.start_time)
            mins, secs = divmod(elapsed, 60)
            hrs, mins = divmod(mins, 60)
            st.markdown(f"""
            <div class='score-display'>
                <div style='color:#8b949e;font-size:0.7rem;text-transform:uppercase;'>Elapsed Time</div>
                <div style='font-size:2rem;font-weight:700;font-family:JetBrains Mono,monospace;color:#79c0ff;'>{hrs:02d}:{mins:02d}:{secs:02d}</div>
                <div style='color:#8b949e;font-size:0.75rem;'>HH:MM:SS</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # Live camera + alerts
        cam_col, info_col = st.columns([3, 2])

        with cam_col:
            st.markdown("### 📷 Live Feed")
            frame_placeholder = st.empty()
            status_row = st.empty()

        with info_col:
            st.markdown("### 📊 Detection Stats")
            stats_placeholder = st.empty()
            st.markdown("### 🚨 Alert Log")
            alert_placeholder = st.empty()

        # ── Camera Loop ──
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("❌ Cannot access webcam. Please check your camera permissions.")
            st.stop()

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 20)

        LOOP_FRAMES = 300  # ~15 sec per refresh cycle at 20fps

        for _ in range(LOOP_FRAMES):
            if not st.session_state.proctoring_active:
                break

            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)  # Mirror view
            annotated, statuses = process_frame(frame)

            # Display frame
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb, channels="RGB", use_container_width=True)

            # Status badges
            def badge(text, level):
                colors_map = {
                    "green": ("rgba(63,185,80,0.15)", "#3fb950"),
                    "red": ("rgba(248,81,73,0.15)", "#f85149"),
                    "yellow": ("rgba(210,153,34,0.15)", "#d29922"),
                    "blue": ("rgba(56,139,253,0.15)", "#388bfd"),
                }
                bg, fg = colors_map.get(level, colors_map["blue"])
                return f"""<span style='display:inline-block;padding:3px 10px;border-radius:20px;
                    font-size:0.75rem;font-weight:600;background:{bg};color:{fg};
                    border:1px solid {fg};font-family:monospace;margin:2px;'>{text}</span>"""

            face_s = statuses.get("face", "N/A")
            person_s = statuses.get("person", "N/A")
            phone_s = statuses.get("phone", "N/A")
            gaze_s = statuses.get("gaze", "N/A")

            face_color = "red" if "ABSENT" in face_s or "MULTIPLE" in face_s else "green"
            person_color = "red" if "PERSONS" in str(person_s) else "green"
            phone_color = "red" if "🔴" in str(phone_s) else "green"
            gaze_color = "yellow" if gaze_s not in ("CENTER", "Initializing...", "NO_TRACKER") else "green"

            status_html = f"""
            <div style='display:flex;flex-wrap:wrap;gap:4px;margin-top:6px;'>
                {badge(f"Face: {face_s}", face_color)}
                {badge(f"Persons: {person_s}", person_color)}
                {badge(f"Phone: {phone_s}", phone_color)}
                {badge(f"Gaze: {gaze_s}", gaze_color)}
            </div>
            """
            status_row.markdown(status_html, unsafe_allow_html=True)

            # Stats
            s = st.session_state.stats
            stats_html = f"""
            <div style='display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:12px;'>
                <div class='stat-card'>
                    <div class='stat-number' style='color:#f85149;'>{s['phone_count']}</div>
                    <div class='stat-label'>Phone Alerts</div>
                </div>
                <div class='stat-card'>
                    <div class='stat-number' style='color:#f85149;'>{s['multi_person_count']}</div>
                    <div class='stat-label'>Multi-Person</div>
                </div>
                <div class='stat-card'>
                    <div class='stat-number' style='color:#d29922;'>{s['eye_movement_count']}</div>
                    <div class='stat-label'>Eye Deviations</div>
                </div>
                <div class='stat-card'>
                    <div class='stat-number' style='color:#388bfd;'>{s['absence_count']}</div>
                    <div class='stat-label'>Absences</div>
                </div>
            </div>
            """
            stats_placeholder.markdown(stats_html, unsafe_allow_html=True)

            # Alert log
            alerts_html = "<div style='max-height:300px;overflow-y:auto;'>"
            for a in st.session_state.alert_log[:15]:
                sev_class = {
                    "high_alert": "alert-high",
                    "medium_alert": "alert-medium",
                    "warning": "alert-warning",
                }.get(a["severity"], "alert-normal")
                icon = {"high_alert": "🔴", "medium_alert": "🟠", "warning": "🟡"}.get(a["severity"], "🟢")
                alerts_html += f"""
                <div class='alert-card {sev_class}'>
                    {icon} [{a['time']}] {a['description']}
                </div>
                """
            if not st.session_state.alert_log:
                alerts_html += "<div class='alert-card alert-normal'>✅ No alerts yet</div>"
            alerts_html += "</div>"
            alert_placeholder.markdown(alerts_html, unsafe_allow_html=True)

            time.sleep(0.05)  # ~20 FPS

        cap.release()

        if st.session_state.proctoring_active:
            st.rerun()


# ─────────────────────────────────────────────
# PAGE: SESSION HISTORY
# ─────────────────────────────────────────────
elif "History" in page:
    st.markdown("# 📋 Session History")

    sessions = attendance.get_all_sessions()

    if not sessions:
        st.info("No exam sessions recorded yet.")
    else:
        # Summary metrics
        total = len(sessions)
        completed = sum(1 for s in sessions if s["status"] == "completed")
        avg_score = sum(s.get("integrity_score") if s.get("integrity_score") is not None else 100 for s in sessions) / total

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Sessions", total)
        m2.metric("Completed", completed)
        m3.metric("Avg Integrity Score", f"{avg_score:.1f}")

        st.markdown("---")

        for s in sessions:
            score = s.get("integrity_score") if s.get("integrity_score") is not None else 100
            grade, emoji = get_integrity_grade(score)
            score_color = "#3fb950" if score >= 75 else "#d29922" if score >= 50 else "#f85149"

            with st.expander(f"{emoji} **{s['student_name']}** | {s['exam_name']} | {s['login_time']} | Score: {score:.0f}/100"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown(f"**Student ID:** {s.get('student_id', 'N/A')}")
                    st.markdown(f"**Login:** {s.get('login_time', 'N/A')}")
                    st.markdown(f"**Logout:** {s.get('logout_time', 'In Progress')}")
                    st.markdown(f"**Duration:** {s.get('exam_duration_minutes') or 0:.1f} min")
                with c2:
                    st.markdown(f"**Phone Detected:** {s.get('phone_detections', 0)}")
                    st.markdown(f"**Multi-Person:** {s.get('multiple_person_detections', 0)}")
                    st.markdown(f"**Eye Deviations:** {s.get('eye_movement_alerts', 0)}")
                    st.markdown(f"**Absences:** {s.get('absence_alerts', 0)}")
                with c3:
                    st.markdown(f"<div style='font-size:2.5rem;font-weight:700;color:{score_color};'>{score:.0f}</div>", unsafe_allow_html=True)
                    st.markdown(f"**Grade:** {grade}")
                    st.markdown(f"**Alerts:** {s.get('total_alerts', 0)} | **Warnings:** {s.get('total_warnings', 0)}")
                    if score <= 0:
                        st.error("🚨 Exam was auto-terminated (score reached 0)")

                # Report generation
                if st.button(f"📄 Generate Report", key=f"report_{s['id']}"):
                    session_data = attendance.get_session_summary(s['id'])
                    report_path = save_report(session_data, s['id'])
                    with open(report_path, "r", encoding="utf-8") as f:
                        report_text = f.read()
                    st.download_button(
                        "⬇️ Download Report",
                        report_text,
                        file_name=os.path.basename(report_path),
                        mime="text/plain",
                        key=f"dl_{s['id']}"
                    )
                    st.code(report_text, language=None)


# ─────────────────────────────────────────────
# PAGE: ANALYTICS
# ─────────────────────────────────────────────
elif "Analytics" in page:
    st.markdown("# 📊 Analytics Dashboard")

    sessions = attendance.get_all_sessions()

    if not sessions:
        st.info("No data available. Run some exam sessions first.")
    else:
        try:
            import pandas as pd
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches

            df = pd.DataFrame(sessions)

            st.markdown("### Integrity Score Distribution")
            scores = df["integrity_score"].fillna(100).tolist()

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            fig.patch.set_facecolor("#0d1117")

            # Histogram
            axes[0].hist(scores, bins=10, color="#388bfd", alpha=0.8, edgecolor="#30363d")
            axes[0].set_facecolor("#161b22")
            axes[0].tick_params(colors="#8b949e")
            axes[0].set_xlabel("Integrity Score", color="#8b949e")
            axes[0].set_ylabel("Count", color="#8b949e")
            axes[0].set_title("Score Distribution", color="#e6edf3", fontweight="bold")
            for spine in axes[0].spines.values():
                spine.set_color("#30363d")

            # Violation breakdown
            viol_labels = ["Phone", "Multi-Person", "Eye Dev.", "Absence"]
            viol_values = [
                df["phone_detections"].fillna(0).sum(),
                df["multiple_person_detections"].fillna(0).sum(),
                df["eye_movement_alerts"].fillna(0).sum(),
                df["absence_alerts"].fillna(0).sum(),
            ]
            colors_bar = ["#f85149", "#f85149", "#d29922", "#388bfd"]
            bars = axes[1].bar(viol_labels, viol_values, color=colors_bar, alpha=0.85)
            axes[1].set_facecolor("#161b22")
            axes[1].tick_params(colors="#8b949e")
            axes[1].set_title("Total Violations by Type", color="#e6edf3", fontweight="bold")
            for spine in axes[1].spines.values():
                spine.set_color("#30363d")
            for bar, val in zip(bars, viol_values):
                axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                              str(int(val)), ha="center", va="bottom", color="#e6edf3")

            plt.tight_layout()
            st.pyplot(fig)

            st.markdown("---")
            st.markdown("### Session Data Table")
            display_cols = ["student_name", "exam_name", "login_time",
                             "exam_duration_minutes", "integrity_score",
                             "phone_detections", "multiple_person_detections",
                             "eye_movement_alerts", "total_alerts"]
            st.dataframe(df[[c for c in display_cols if c in df.columns]],
                          use_container_width=True)

        except ImportError:
            st.warning("Pandas/Matplotlib not available for analytics charts.")
            st.json(sessions[:5])


# ─────────────────────────────────────────────
# PAGE: ABOUT
# ─────────────────────────────────────────────
elif "About" in page:
    st.markdown("# ℹ️ About This System")

    st.markdown("""
    ## AI-Based Online Examination Proctoring System

    A computer vision-powered exam monitoring system that automatically detects
    suspicious activities during online exams.

    ---

    ### 🧠 AI Modules

    | Module | Technology | Detects |
    |--------|-----------|---------|
    | Face Detection | OpenCV Haar Cascade / YOLOv8 | Candidate presence |
    | Person Detection | YOLOv8 (COCO class 0) | Multiple people |
    | Phone Detection | YOLOv8 (COCO classes 67, 63) | Cell phone, laptop |
    | Eye Gaze Tracking | MediaPipe Face Mesh | Iris direction |
    | Attendance Logging | SQLite3 | Session records |
    | Report Generation | ReportLab / Text | PDF/TXT reports |

    ---

    ### 📐 Integrity Score Formula

    ```
    Score = 100
    Score -= phone_detections  × 10
    Score -= multi_person       × 15
    Score -= eye_deviations     × 2
    Score -= absences           × 5
    ```

    | Score | Grade |
    |-------|-------|
    | 90–100 | 🟢 Excellent |
    | 75–89 | 🟡 Good |
    | 60–74 | 🟠 Moderate |
    | 40–59 | 🔴 Poor |
    | 0–39 | ⛔ Critical |

    ---

    ### 🗂️ Evidence Storage

    Screenshots are automatically saved to `evidence/` when:
    - Mobile phone detected
    - Multiple persons detected
    - Candidate absent

    ### 📦 Tech Stack
    - **Python 3.11+**
    - **OpenCV** — Video capture & image processing
    - **YOLOv8 (Ultralytics)** — Object & person detection
    - **MediaPipe** — Face mesh & iris tracking
    - **Streamlit** — Web dashboard
    - **SQLite3** — Attendance database
    - **ReportLab** — PDF report generation
    """)
