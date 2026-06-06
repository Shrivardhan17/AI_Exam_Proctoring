"""
Attendance Logging Module
Records exam sessions and events in SQLite database
"""

import sqlite3
import os
from datetime import datetime


DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "database", "exam.db")


def get_connection():
    """Get SQLite database connection."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)


def initialize_database():
    """Create all required tables if they don't exist."""
    conn = get_connection()
    cursor = conn.cursor()

    # Attendance table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_name TEXT NOT NULL,
            student_id TEXT,
            exam_name TEXT,
            login_time TEXT NOT NULL,
            logout_time TEXT,
            exam_duration_minutes REAL,
            integrity_score REAL DEFAULT 100.0,
            status TEXT DEFAULT 'active'
        )
    """)

    # Alert events table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS alert_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            alert_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            description TEXT,
            screenshot_path TEXT,
            FOREIGN KEY (session_id) REFERENCES attendance(id)
        )
    """)

    # Exam sessions summary table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS exam_summary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL UNIQUE,
            phone_detections INTEGER DEFAULT 0,
            multiple_person_detections INTEGER DEFAULT 0,
            eye_movement_alerts INTEGER DEFAULT 0,
            absence_alerts INTEGER DEFAULT 0,
            total_alerts INTEGER DEFAULT 0,
            total_warnings INTEGER DEFAULT 0,
            final_integrity_score REAL DEFAULT 100.0,
            FOREIGN KEY (session_id) REFERENCES attendance(id)
        )
    """)

    conn.commit()
    conn.close()
    print(f"[Database] Initialized at {DB_PATH}")


def start_session(student_name: str, student_id: str = "", exam_name: str = "Exam") -> int:
    """
    Record exam start and return session_id.
    """
    conn = get_connection()
    cursor = conn.cursor()
    login_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO attendance (student_name, student_id, exam_name, login_time, status)
        VALUES (?, ?, ?, ?, 'active')
    """, (student_name, student_id, exam_name, login_time))

    session_id = cursor.lastrowid

    # Initialize summary row
    cursor.execute("""
        INSERT INTO exam_summary (session_id) VALUES (?)
    """, (session_id,))

    conn.commit()
    conn.close()
    print(f"[Attendance] Session started: ID={session_id}, Student={student_name}")
    return session_id


def end_session(session_id: int, integrity_score: float = 100.0):
    """Record exam end time and final integrity score."""
    conn = get_connection()
    cursor = conn.cursor()
    logout_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Get login time to calculate duration
    cursor.execute("SELECT login_time FROM attendance WHERE id = ?", (session_id,))
    row = cursor.fetchone()
    duration = 0.0
    if row:
        login_dt = datetime.strptime(row[0], "%Y-%m-%d %H:%M:%S")
        logout_dt = datetime.strptime(logout_time, "%Y-%m-%d %H:%M:%S")
        duration = (logout_dt - login_dt).total_seconds() / 60.0

    cursor.execute("""
        UPDATE attendance
        SET logout_time = ?, exam_duration_minutes = ?, integrity_score = ?, status = 'completed'
        WHERE id = ?
    """, (logout_time, round(duration, 2), round(integrity_score, 2), session_id))

    conn.commit()
    conn.close()
    print(f"[Attendance] Session ended: ID={session_id}, Duration={duration:.1f} min, Score={integrity_score:.1f}")


def log_alert(session_id: int, alert_type: str, severity: str,
              description: str = "", screenshot_path: str = ""):
    """
    Log an alert event for a session.
    alert_type: 'phone_detected', 'multiple_persons', 'eye_movement', 'absence', etc.
    severity: 'warning', 'medium_alert', 'high_alert'
    """
    conn = get_connection()
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO alert_events (session_id, timestamp, alert_type, severity, description, screenshot_path)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (session_id, timestamp, alert_type, severity, description, screenshot_path))

    # Update summary counts
    if alert_type == "phone_detected":
        cursor.execute("UPDATE exam_summary SET phone_detections = phone_detections + 1 WHERE session_id = ?", (session_id,))
    elif alert_type == "multiple_persons":
        cursor.execute("UPDATE exam_summary SET multiple_person_detections = multiple_person_detections + 1 WHERE session_id = ?", (session_id,))
    elif alert_type == "eye_movement":
        cursor.execute("UPDATE exam_summary SET eye_movement_alerts = eye_movement_alerts + 1 WHERE session_id = ?", (session_id,))
    elif alert_type == "absence":
        cursor.execute("UPDATE exam_summary SET absence_alerts = absence_alerts + 1 WHERE session_id = ?", (session_id,))

    if severity == "high_alert":
        cursor.execute("UPDATE exam_summary SET total_alerts = total_alerts + 1 WHERE session_id = ?", (session_id,))
    else:
        cursor.execute("UPDATE exam_summary SET total_warnings = total_warnings + 1 WHERE session_id = ?", (session_id,))

    conn.commit()
    conn.close()


def update_integrity_score(session_id: int, score: float):
    """Update live integrity score in summary."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE exam_summary SET final_integrity_score = ? WHERE session_id = ?
    """, (round(score, 2), session_id))
    conn.commit()
    conn.close()


def get_session_summary(session_id: int) -> dict:
    """Fetch full session summary for report generation."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT a.*, s.*
        FROM attendance a
        LEFT JOIN exam_summary s ON a.id = s.session_id
        WHERE a.id = ?
    """, (session_id,))
    row = cursor.fetchone()

    cursor.execute("""
        SELECT * FROM alert_events WHERE session_id = ? ORDER BY timestamp
    """, (session_id,))
    alerts = [dict(r) for r in cursor.fetchall()]

    conn.close()

    if row:
        return {"session": dict(row), "alerts": alerts}
    return {}


def get_all_sessions() -> list:
    """Get all exam sessions for dashboard."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT a.id, a.student_name, a.student_id, a.exam_name,
               a.login_time, a.logout_time, a.exam_duration_minutes,
               a.integrity_score, a.status,
               s.phone_detections, s.multiple_person_detections,
               s.eye_movement_alerts, s.absence_alerts,
               s.total_alerts, s.total_warnings
        FROM attendance a
        LEFT JOIN exam_summary s ON a.id = s.session_id
        ORDER BY a.login_time DESC
    """)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


# Initialize database on import
initialize_database()
