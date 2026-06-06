# 🎓 AI-Based Online Examination Proctoring System

A production-grade, computer vision-powered exam monitoring system that automatically
detects suspicious activities during online examinations using YOLOv8, MediaPipe,
OpenCV, and Streamlit.

---

## 📸 Features

| Module | Technology | What It Detects |
|--------|-----------|-----------------|
| **Face Detection** | OpenCV Haar Cascade | Candidate presence / absence |
| **Multi-Person Detection** | YOLOv8 (COCO person) | Extra people in frame |
| **Phone Detection** | YOLOv8 (COCO objects) | Cell phone, laptop, tablet |
| **Eye Gaze Tracking** | MediaPipe Face Mesh + Iris | Looking left/right/up/down |
| **Attendance Logging** | SQLite3 | Login/logout timestamps |
| **Report Generation** | ReportLab / Plain text | PDF & TXT integrity reports |

---

## 🚀 Installation

### 1. Clone / Download the Project

```bash
cd AI_Exam_Proctoring
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download YOLOv8 Model

The YOLOv8n model is automatically downloaded on first run.
To pre-download manually:

```python
from ultralytics import YOLO
YOLO("yolov8n.pt")   # downloads to current directory
```

Then move `yolov8n.pt` into `models/`.

---

## ▶️ Running the Application

```bash
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

---

## 🗂️ Project Structure

```
AI_Exam_Proctoring/
│
├── app.py                      # Main Streamlit dashboard
│
├── modules/
│   ├── __init__.py
│   ├── face_detection.py       # Haar Cascade / YOLOv8 face detector
│   ├── person_detection.py     # YOLOv8 multi-person detector
│   ├── phone_detection.py      # YOLOv8 object detector (phone, laptop)
│   ├── eye_tracking.py         # MediaPipe iris gaze tracker
│   ├── attendance.py           # SQLite session management
│   └── report.py               # Report & integrity score engine
│
├── models/
│   └── yolov8n.pt              # YOLOv8 nano weights (auto-downloaded)
│
├── database/
│   └── exam.db                 # SQLite database (auto-created)
│
├── reports/                    # Generated TXT/PDF reports
│
├── evidence/                   # Auto-saved violation screenshots
│
├── assets/                     # Static assets
│
└── requirements.txt
```

---

## 📊 Integrity Score Formula

```
score = 100
score -= phone_count          × 10   (per detection burst)
score -= multiple_person_count × 15   (per detection burst)
score -= eye_movement_count   × 2    (per gaze-away event)
score -= absence_count        × 5    (per absence event)
```

| Score Range | Grade     | Recommendation |
|-------------|-----------|----------------|
| 90 – 100    | 🟢 Excellent | Candidate appears honest |
| 75 – 89     | 🟡 Good     | Minor concerns, review flagged segments |
| 60 – 74     | 🟠 Moderate | Manual review recommended |
| 40 – 59     | 🔴 Poor     | Significant violations, careful review |
| 0 – 39      | ⛔ Critical | Consider disqualification |

---

## 🗄️ Database Schema

### `attendance` table
| Column | Type | Description |
|--------|------|-------------|
| id | INTEGER PK | Session ID |
| student_name | TEXT | Candidate full name |
| student_id | TEXT | Roll number / ID |
| exam_name | TEXT | Name of the exam |
| login_time | TEXT | ISO timestamp of start |
| logout_time | TEXT | ISO timestamp of end |
| exam_duration_minutes | REAL | Total duration |
| integrity_score | REAL | Final score 0–100 |
| status | TEXT | active / completed |

### `alert_events` table
| Column | Type | Description |
|--------|------|-------------|
| id | INTEGER PK | Event ID |
| session_id | INTEGER FK | Links to attendance |
| timestamp | TEXT | When alert occurred |
| alert_type | TEXT | phone_detected / multiple_persons / eye_movement / absence |
| severity | TEXT | high_alert / medium_alert / warning |
| description | TEXT | Human-readable description |
| screenshot_path | TEXT | Path to evidence image |

### `exam_summary` table
| Column | Type | Description |
|--------|------|-------------|
| session_id | INTEGER FK | Links to attendance |
| phone_detections | INTEGER | Count of phone alert bursts |
| multiple_person_detections | INTEGER | Count of multi-person bursts |
| eye_movement_alerts | INTEGER | Count of gaze-away events |
| absence_alerts | INTEGER | Count of absence events |
| total_alerts | INTEGER | Total high alerts |
| total_warnings | INTEGER | Total warnings |
| final_integrity_score | REAL | Computed integrity score |

---

## 📄 Sample Report Output

```
╔══════════════════════════════════════════════════════════════╗
║          AI EXAM PROCTORING SYSTEM - INTEGRITY REPORT         ║
╚══════════════════════════════════════════════════════════════╝

  Generated: 2024-12-15 14:32:07

  CANDIDATE INFORMATION
  Name         : John Doe
  Student ID   : CS2021001
  Exam         : Data Structures Final
  Duration     : 60.0 minutes

  VIOLATION SUMMARY
  Mobile Phone Detected     : 2 time(s)    🔴 HIGH ALERT
  Multiple Persons Detected : 1 time(s)    🔴 HIGH ALERT
  Eye Movement Alerts       : 5 time(s)    🟠 MEDIUM
  Absence Alerts            : 0 time(s)    ✅ Clean

  INTEGRITY SCORE
  Score : 65.0 / 100   🟠 MODERATE
```

---

## 🔧 Configuration

Edit thresholds directly in the module files:

**Eye Tracking** (`modules/eye_tracking.py`):
```python
EyeTracker(
    look_away_threshold=0.35,   # horizontal gaze deviation
    vertical_threshold=0.28     # vertical gaze deviation
)
```

**YOLOv8 Confidence** (`modules/person_detection.py`, `modules/phone_detection.py`):
```python
PersonDetector(conf_threshold=0.5)
PhoneDetector(conf_threshold=0.45)
```

**Alert Cooldowns** (`app.py`):
```python
should_alert("phone", cooldown_seconds=8)
should_alert("absence", cooldown_seconds=5)
```

---

## 📦 Dependencies

```
opencv-python>=4.8.0
ultralytics>=8.0.0
mediapipe>=0.10.0
streamlit>=1.28.0
pandas>=2.0.0
numpy>=1.24.0
Pillow>=10.0.0
matplotlib>=3.7.0
reportlab>=4.0.0
```

---

## 🛠️ Advanced Extensions

- **Email Alerts**: Integrate `smtplib` with SMTP credentials in a `.env` file
- **Multi-candidate**: Add candidate selection in session setup
- **Cloud Storage**: Replace local SQLite with PostgreSQL via `psycopg2`
- **REST API**: Wrap modules with FastAPI for LMS integration
- **Browser Extension**: Use `streamlit-webrtc` for browser-based webcam access

---

## 👨‍💻 Authors

Final Year B.E. / B.Tech Computer Science Project  
AI & Computer Vision Track

---

## 📜 License

MIT License — Free for academic and educational use.
