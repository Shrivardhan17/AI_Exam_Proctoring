"""
Report Generation Module
Generates PDF/text exam integrity reports
"""

import os
from datetime import datetime


REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")


def calculate_integrity_score(phone_count=0, multiple_person_count=0,
                               eye_movement_count=0, absence_count=0):
    """
    Calculate AI Cheating / Integrity Score.
    Formula:
        score = 100
        score -= phone_count * 10
        score -= multiple_person_count * 15
        score -= eye_movement_count * 2
        score -= absence_count * 5
    """
    score = 100.0
    score -= phone_count * 10
    score -= multiple_person_count * 15
    score -= eye_movement_count * 2
    score -= absence_count * 5
    return max(0.0, round(score, 2))


def get_integrity_grade(score):
    """Return grade label for integrity score."""
    if score >= 90:
        return "EXCELLENT", "🟢"
    elif score >= 75:
        return "GOOD", "🟡"
    elif score >= 60:
        return "MODERATE", "🟠"
    elif score >= 40:
        return "POOR", "🔴"
    else:
        return "CRITICAL", "⛔"


def generate_text_report(session_data: dict) -> str:
    """
    Generate a text-based exam integrity report.
    Returns the report as a string.
    """
    session = session_data.get("session", {})
    alerts = session_data.get("alerts", [])

    student_name = session.get("student_name", "Unknown")
    student_id = session.get("student_id", "N/A")
    exam_name = session.get("exam_name", "Exam")
    login_time = session.get("login_time", "N/A")
    logout_time = session.get("logout_time", "N/A")
    duration = session.get("exam_duration_minutes", 0)
    phone_detections = session.get("phone_detections", 0) or 0
    multiple_persons = session.get("multiple_person_detections", 0) or 0
    eye_movements = session.get("eye_movement_alerts", 0) or 0
    absences = session.get("absence_alerts", 0) or 0
    total_alerts = session.get("total_alerts", 0) or 0
    total_warnings = session.get("total_warnings", 0) or 0

    integrity_score = calculate_integrity_score(
        phone_detections, multiple_persons, eye_movements, absences
    )
    grade, emoji = get_integrity_grade(integrity_score)

    report = f"""
╔══════════════════════════════════════════════════════════════╗
║          AI EXAM PROCTORING SYSTEM - INTEGRITY REPORT         ║
╚══════════════════════════════════════════════════════════════╝

  Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

──────────────────────────────────────────────────────────────
  CANDIDATE INFORMATION
──────────────────────────────────────────────────────────────
  Name         : {student_name}
  Student ID   : {student_id}
  Exam         : {exam_name}
  Login Time   : {login_time}
  Logout Time  : {logout_time or 'Session Active'}
  Duration     : {duration:.1f} minutes

──────────────────────────────────────────────────────────────
  VIOLATION SUMMARY
──────────────────────────────────────────────────────────────
  Mobile Phone Detected     : {phone_detections} time(s)       {'🔴 HIGH ALERT' if phone_detections > 0 else '✅ Clean'}
  Multiple Persons Detected : {multiple_persons} time(s)       {'🔴 HIGH ALERT' if multiple_persons > 0 else '✅ Clean'}
  Eye Movement Alerts       : {eye_movements} time(s)       {'🟠 MEDIUM' if eye_movements > 0 else '✅ Clean'}
  Absence Alerts            : {absences} time(s)       {'🟡 WARNING' if absences > 0 else '✅ Clean'}

  Total High Alerts         : {total_alerts}
  Total Warnings            : {total_warnings}

──────────────────────────────────────────────────────────────
  INTEGRITY SCORE
──────────────────────────────────────────────────────────────
  Score : {integrity_score:.1f} / 100   {emoji} {grade}

  Breakdown:
    Base Score               :  100.0
    Phone Deductions         : -{phone_detections * 10:.1f}  ({phone_detections} × 10)
    Multiple Person Deduct.  : -{multiple_persons * 15:.1f}  ({multiple_persons} × 15)
    Eye Movement Deduct.     : -{eye_movements * 2:.1f}  ({eye_movements} × 2)
    Absence Deductions       : -{absences * 5:.1f}  ({absences} × 5)
    ─────────────────────────────────────
    Final Score              :  {integrity_score:.1f}

──────────────────────────────────────────────────────────────
  ALERT TIMELINE
──────────────────────────────────────────────────────────────"""

    if alerts:
        for i, alert in enumerate(alerts[:20], 1):  # Show first 20 alerts
            report += f"\n  [{i:03d}] {alert.get('timestamp', 'N/A')} | {alert.get('severity', '').upper():12} | {alert.get('description', alert.get('alert_type', 'N/A'))}"
        if len(alerts) > 20:
            report += f"\n  ... and {len(alerts) - 20} more events."
    else:
        report += "\n  No alerts recorded."

    report += f"""

──────────────────────────────────────────────────────────────
  EXAMINER RECOMMENDATION
──────────────────────────────────────────────────────────────
"""
    if integrity_score >= 90:
        report += "  ✅ Candidate appears to have maintained examination integrity.\n     No significant violations detected."
    elif integrity_score >= 70:
        report += "  🟡 Minor violations detected. Manual review recommended\n     for flagged time segments."
    elif integrity_score >= 50:
        report += "  🟠 Multiple violations detected. Examiner should review\n     evidence screenshots and alert timeline carefully."
    else:
        report += "  🔴 CRITICAL: Significant integrity violations detected.\n     Immediate examiner review and possible disqualification\n     should be considered."

    report += f"""

══════════════════════════════════════════════════════════════
  End of Report — AI Exam Proctoring System
══════════════════════════════════════════════════════════════
"""
    return report


def save_report(session_data: dict, session_id: int) -> str:
    """
    Save report to file and return file path.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    report_text = generate_text_report(session_data)

    student_name = session_data.get("session", {}).get("student_name", "unknown")
    safe_name = "".join(c if c.isalnum() else "_" for c in student_name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"report_{safe_name}_{session_id}_{timestamp}.txt"
    filepath = os.path.join(REPORTS_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"[Report] Saved to {filepath}")
    return filepath


def generate_pdf_report(session_data: dict, session_id: int) -> str:
    """
    Generate PDF report using ReportLab.
    Returns file path.
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                         Table, TableStyle, HRFlowable)
        from reportlab.lib.enums import TA_CENTER, TA_LEFT

        os.makedirs(REPORTS_DIR, exist_ok=True)
        session = session_data.get("session", {})
        alerts = session_data.get("alerts", [])

        student_name = session.get("student_name", "Unknown")
        safe_name = "".join(c if c.isalnum() else "_" for c in student_name)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"report_{safe_name}_{session_id}_{timestamp}.pdf"
        filepath = os.path.join(REPORTS_DIR, filename)

        doc = SimpleDocTemplate(filepath, pagesize=A4,
                                 topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()
        story = []

        # Title
        title_style = ParagraphStyle('Title', parent=styles['Title'],
                                      fontSize=18, textColor=colors.HexColor('#1a2744'),
                                      spaceAfter=6)
        story.append(Paragraph("AI Exam Proctoring System", title_style))
        story.append(Paragraph("Examination Integrity Report", styles['Heading2']))
        story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#1a2744')))
        story.append(Spacer(1, 0.5*cm))

        # Candidate info table
        phone_count = session.get("phone_detections", 0) or 0
        multi_count = session.get("multiple_person_detections", 0) or 0
        eye_count = session.get("eye_movement_alerts", 0) or 0
        absence_count = session.get("absence_alerts", 0) or 0
        integrity_score = calculate_integrity_score(phone_count, multi_count, eye_count, absence_count)
        grade, _ = get_integrity_grade(integrity_score)

        info_data = [
            ["Student Name", session.get("student_name", "N/A")],
            ["Student ID", session.get("student_id", "N/A")],
            ["Exam", session.get("exam_name", "N/A")],
            ["Login Time", session.get("login_time", "N/A")],
            ["Logout Time", session.get("logout_time", "N/A")],
            ["Duration", f"{session.get('exam_duration_minutes', 0):.1f} minutes"],
        ]

        info_table = Table(info_data, colWidths=[5*cm, 10*cm])
        info_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#e8ecf4')),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(info_table)
        story.append(Spacer(1, 0.5*cm))

        # Violations summary
        story.append(Paragraph("Violation Summary", styles['Heading3']))
        viol_data = [
            ["Violation Type", "Count", "Status"],
            ["Mobile Phone Detected", str(phone_count),
             "HIGH ALERT" if phone_count > 0 else "Clean"],
            ["Multiple Persons", str(multi_count),
             "HIGH ALERT" if multi_count > 0 else "Clean"],
            ["Eye Movement Alerts", str(eye_count),
             "MEDIUM" if eye_count > 0 else "Clean"],
            ["Absence Alerts", str(absence_count),
             "WARNING" if absence_count > 0 else "Clean"],
        ]

        viol_table = Table(viol_data, colWidths=[7*cm, 3*cm, 5*cm])
        viol_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a2744')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('PADDING', (0, 0), (-1, -1), 6),
            ('ALIGN', (1, 0), (1, -1), 'CENTER'),
        ]))
        story.append(viol_table)
        story.append(Spacer(1, 0.5*cm))

        # Integrity score
        score_color = colors.HexColor('#27ae60') if integrity_score >= 75 else \
                      colors.HexColor('#f39c12') if integrity_score >= 50 else \
                      colors.HexColor('#e74c3c')

        score_style = ParagraphStyle('Score', parent=styles['Normal'],
                                      fontSize=24, textColor=score_color,
                                      alignment=TA_CENTER, spaceAfter=6)
        story.append(Paragraph(f"Integrity Score: {integrity_score:.1f}/100 — {grade}",
                                score_style))
        story.append(Spacer(1, 0.3*cm))

        # Alert timeline
        if alerts:
            story.append(Paragraph("Alert Timeline (First 30 Events)", styles['Heading3']))
            alert_data = [["#", "Timestamp", "Type", "Severity", "Description"]]
            for i, alert in enumerate(alerts[:30], 1):
                alert_data.append([
                    str(i),
                    alert.get("timestamp", "")[-8:],  # time only
                    alert.get("alert_type", ""),
                    alert.get("severity", ""),
                    alert.get("description", "")[:40],
                ])
            alert_table = Table(alert_data, colWidths=[1*cm, 2.5*cm, 3.5*cm, 3*cm, 5*cm])
            alert_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 0.3, colors.lightgrey),
                ('PADDING', (0, 0), (-1, -1), 4),
            ]))
            story.append(alert_table)

        story.append(Spacer(1, 1*cm))
        story.append(Paragraph(
            f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | AI Exam Proctoring System",
            styles['Normal']
        ))

        doc.build(story)
        print(f"[Report] PDF saved to {filepath}")
        return filepath

    except ImportError:
        print("[Report] ReportLab not installed. Falling back to text report.")
        return save_report(session_data, session_id)
