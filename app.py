import base64
import json
import os
import secrets
import sqlite3
from datetime import datetime
from functools import wraps
from typing import Any, Optional

from dotenv import load_dotenv
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import check_password_hash, generate_password_hash

from services.location_service import LocationInsightService
from services.openai_service import GeminiTransientError, MedicalAssistantService
from services.report_service import MedicalReportService, ReportProcessingError

load_dotenv(override=True)

APP_DEFAULT_TITLE = "SEHAT META"
APP_TAGLINE = "Understand Your Health. Live Better."

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "sehat-meta-dev-secret-change-in-prod")
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB request cap (10 MB file cap)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["UPLOAD_FOLDER"] = os.getenv(
    "UPLOAD_FOLDER",
    os.path.join(os.path.dirname(__file__), "private_uploads"),
)

assistant_service: Optional[MedicalAssistantService] = None
location_service = LocationInsightService()
report_service: Optional[MedicalReportService] = None
DATABASE_PATH = os.path.join(os.path.dirname(__file__), "medi_ai.db")


def get_app_title() -> str:
    configured = os.getenv("APP_TITLE", "").strip()
    if not configured or configured == "Medi AI Care Companion":
        return APP_DEFAULT_TITLE
    return configured


def get_assistant_service() -> MedicalAssistantService:
    global assistant_service
    if assistant_service is None:
        assistant_service = MedicalAssistantService()
    return assistant_service


def get_report_service() -> MedicalReportService:
    global report_service
    upload_folder = app.config.get("UPLOAD_FOLDER") or os.path.join(os.path.dirname(__file__), "private_uploads")
    if report_service is None or os.path.abspath(report_service.upload_root) != os.path.abspath(upload_folder):
        report_service = MedicalReportService(upload_root=upload_folder)
    return report_service


def _safe_messages(payload: Any) -> list[dict[str, str]]:
    if not isinstance(payload, list):
        return []

    sanitized_messages: list[dict[str, str]] = []
    for item in payload[-8:]:
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue

        cleaned_content = content.strip()
        if not cleaned_content:
            continue

        sanitized_messages.append({"role": role, "content": cleaned_content[:4000]})

    return sanitized_messages


def _safe_text(value: Any, max_length: int = 1000) -> str:
    if value is None:
        return ""
    return str(value).strip()[:max_length]


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def get_db_connection() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db() -> None:
    connection = get_db_connection()
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                location TEXT DEFAULT ''
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS user_health_profiles (
                user_id INTEGER PRIMARY KEY,
                age_group TEXT NOT NULL DEFAULT '',
                conditions TEXT NOT NULL DEFAULT '',
                medications TEXT NOT NULL DEFAULT '',
                care_focus TEXT NOT NULL DEFAULT '',
                preferred_language TEXT NOT NULL DEFAULT 'English',
                recent_chat_summary TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS medical_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                report_name TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                mime_type TEXT NOT NULL DEFAULT 'application/octet-stream',
                file_size INTEGER NOT NULL DEFAULT 0,
                report_type TEXT NOT NULL DEFAULT 'Medical Report',
                report_language TEXT NOT NULL DEFAULT 'English',
                preferred_language TEXT NOT NULL DEFAULT 'English',
                extracted_text TEXT NOT NULL DEFAULT '',
                analysis_result TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_medical_reports_user_created
            ON medical_reports (user_id, created_at DESC)
            """
        )
        connection.commit()
    finally:
        connection.close()


def current_user() -> Optional[sqlite3.Row]:
    user_id = session.get("user_id")
    if not user_id:
        return None

    connection = get_db_connection()
    try:
        return connection.execute(
            "SELECT id, full_name, email, location FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    finally:
        connection.close()


def _get_user_profile(user_id: int) -> dict[str, str]:
    connection = get_db_connection()
    try:
        row = connection.execute(
            """
            SELECT age_group, conditions, medications, care_focus, preferred_language, recent_chat_summary, updated_at
            FROM user_health_profiles
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
    finally:
        connection.close()

    if not row:
        return {
            "age_group": "",
            "conditions": "",
            "medications": "",
            "focus": "",
            "preferred_language": "English",
            "recent_chat_summary": "",
            "updated_at": "",
        }
    return {
        "age_group": row["age_group"] or "",
        "conditions": row["conditions"] or "",
        "medications": row["medications"] or "",
        "focus": row["care_focus"] or "",
        "preferred_language": row["preferred_language"] or "English",
        "recent_chat_summary": row["recent_chat_summary"] or "",
        "updated_at": row["updated_at"] or "",
    }


def _upsert_user_profile(
    user_id: int,
    age_group: Optional[str] = None,
    conditions: Optional[str] = None,
    medications: Optional[str] = None,
    care_focus: Optional[str] = None,
    preferred_language: Optional[str] = None,
    recent_chat_summary: Optional[str] = None,
) -> None:
    existing = _get_user_profile(user_id)
    merged = {
        "age_group": age_group if age_group is not None else existing["age_group"],
        "conditions": conditions if conditions is not None else existing["conditions"],
        "medications": medications if medications is not None else existing["medications"],
        "care_focus": care_focus if care_focus is not None else existing["focus"],
        "preferred_language": preferred_language if preferred_language is not None else existing["preferred_language"],
        "recent_chat_summary": recent_chat_summary if recent_chat_summary is not None else existing["recent_chat_summary"],
        "updated_at": _now_iso(),
    }

    connection = get_db_connection()
    try:
        connection.execute(
            """
            INSERT INTO user_health_profiles (
                user_id, age_group, conditions, medications, care_focus, preferred_language, recent_chat_summary, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                age_group = excluded.age_group,
                conditions = excluded.conditions,
                medications = excluded.medications,
                care_focus = excluded.care_focus,
                preferred_language = excluded.preferred_language,
                recent_chat_summary = excluded.recent_chat_summary,
                updated_at = excluded.updated_at
            """,
            (
                user_id,
                merged["age_group"],
                merged["conditions"],
                merged["medications"],
                merged["care_focus"],
                merged["preferred_language"],
                merged["recent_chat_summary"],
                merged["updated_at"],
            ),
        )
        connection.commit()
    finally:
        connection.close()


def _deserialize_report_row(row: sqlite3.Row) -> dict[str, Any]:
    raw_analysis = row["analysis_result"] or "{}"
    try:
        analysis = json.loads(raw_analysis)
    except json.JSONDecodeError:
        analysis = {}
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "report_name": row["report_name"],
        "original_filename": row["original_filename"],
        "stored_filename": row["stored_filename"],
        "mime_type": row["mime_type"],
        "file_size": row["file_size"],
        "report_type": row["report_type"],
        "report_language": row["report_language"],
        "preferred_language": row["preferred_language"],
        "extracted_text": row["extracted_text"],
        "analysis": analysis,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _list_user_reports(user_id: int, limit: int = 50) -> list[dict[str, Any]]:
    connection = get_db_connection()
    try:
        rows = connection.execute(
            """
            SELECT id, user_id, report_name, original_filename, stored_filename, mime_type, file_size,
                   report_type, report_language, preferred_language, extracted_text, analysis_result,
                   created_at, updated_at
            FROM medical_reports
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    finally:
        connection.close()
    return [_deserialize_report_row(row) for row in rows]


def _get_user_report(user_id: int, report_id: int) -> Optional[dict[str, Any]]:
    connection = get_db_connection()
    try:
        row = connection.execute(
            """
            SELECT id, user_id, report_name, original_filename, stored_filename, mime_type, file_size,
                   report_type, report_language, preferred_language, extracted_text, analysis_result,
                   created_at, updated_at
            FROM medical_reports
            WHERE id = ? AND user_id = ?
            """,
            (report_id, user_id),
        ).fetchone()
    finally:
        connection.close()
    return _deserialize_report_row(row) if row else None


def _create_user_report(
    user_id: int,
    report_name: str,
    original_filename: str,
    stored_filename: str,
    mime_type: str,
    file_size: int,
    report_type: str,
    report_language: str,
    preferred_language: str,
    extracted_text: str,
    analysis: dict[str, Any],
) -> int:
    now = _now_iso()
    connection = get_db_connection()
    try:
        cursor = connection.execute(
            """
            INSERT INTO medical_reports (
                user_id, report_name, original_filename, stored_filename, mime_type, file_size,
                report_type, report_language, preferred_language, extracted_text, analysis_result,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                report_name,
                original_filename,
                stored_filename,
                mime_type,
                file_size,
                report_type,
                report_language,
                preferred_language,
                extracted_text,
                json.dumps(analysis, ensure_ascii=False),
                now,
                now,
            ),
        )
        connection.commit()
        return int(cursor.lastrowid)
    finally:
        connection.close()


def _update_user_report(
    user_id: int,
    report_id: int,
    report_name: Optional[str] = None,
    original_filename: Optional[str] = None,
    stored_filename: Optional[str] = None,
    mime_type: Optional[str] = None,
    file_size: Optional[int] = None,
    report_type: Optional[str] = None,
    report_language: Optional[str] = None,
    preferred_language: Optional[str] = None,
    extracted_text: Optional[str] = None,
    analysis: Optional[dict[str, Any]] = None,
) -> bool:
    existing = _get_user_report(user_id, report_id)
    if not existing:
        return False

    connection = get_db_connection()
    try:
        connection.execute(
            """
            UPDATE medical_reports
            SET report_name = ?,
                original_filename = ?,
                stored_filename = ?,
                mime_type = ?,
                file_size = ?,
                report_type = ?,
                report_language = ?,
                preferred_language = ?,
                extracted_text = ?,
                analysis_result = ?,
                updated_at = ?
            WHERE id = ? AND user_id = ?
            """,
            (
                report_name if report_name is not None else existing["report_name"],
                original_filename if original_filename is not None else existing["original_filename"],
                stored_filename if stored_filename is not None else existing["stored_filename"],
                mime_type if mime_type is not None else existing["mime_type"],
                file_size if file_size is not None else existing["file_size"],
                report_type if report_type is not None else existing["report_type"],
                report_language if report_language is not None else existing["report_language"],
                preferred_language if preferred_language is not None else existing["preferred_language"],
                extracted_text if extracted_text is not None else existing["extracted_text"],
                json.dumps(analysis, ensure_ascii=False) if analysis is not None else json.dumps(existing["analysis"], ensure_ascii=False),
                _now_iso(),
                report_id,
                user_id,
            ),
        )
        connection.commit()
        return True
    finally:
        connection.close()


def _delete_user_report(user_id: int, report_id: int) -> Optional[str]:
    existing = _get_user_report(user_id, report_id)
    if not existing:
        return None
    connection = get_db_connection()
    try:
        connection.execute(
            "DELETE FROM medical_reports WHERE id = ? AND user_id = ?",
            (report_id, user_id),
        )
        connection.commit()
        return existing["stored_filename"]
    finally:
        connection.close()


def _build_weather_precautions_safe(weather: dict[str, Any], conditions: str = "") -> list[str]:
    try:
        return location_service.build_weather_precautions(weather, conditions)
    except TypeError:
        return location_service.build_weather_precautions(weather)


def _generate_csrf_token() -> str:
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


@app.context_processor
def inject_template_globals():
    return {
        "app_title": get_app_title(),
        "app_tagline": APP_TAGLINE,
        "csrf_token": _generate_csrf_token,
    }


init_db()


@app.after_request
def add_security_and_cache_headers(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    return response


@app.before_request
def before_request_checks():
    host = request.host.split(":")[0].strip().lower()
    if host == "127.0.0.0":
        port = request.host.split(":")[1] if ":" in request.host else os.getenv("PORT", "5000")
        return redirect(f"http://localhost:{port}{request.full_path.rstrip('?')}", code=302)

    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        if app.config.get("TESTING") and not app.config.get("ENFORCE_CSRF_IN_TESTS"):
            return None
        expected = session.get("_csrf_token", "")
        provided = (
            request.headers.get("X-CSRF-Token")
            or request.form.get("csrf_token")
            or ((request.get_json(silent=True) or {}).get("csrf_token") if request.is_json else "")
            or ""
        )
        if not expected or not provided or not secrets.compare_digest(str(expected), str(provided)):
            if request.path.startswith("/api/"):
                return jsonify({"error": "Invalid or missing security token. Please refresh the page."}), 403
            flash("Your session check expired. Please try submitting the form again.", "error")
            return redirect(request.referrer or url_for("login_page")), 403
    return None


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    msg = "Uploaded file is too large. Maximum allowed report size is 10 MB."
    if request.path.startswith("/api/"):
        return jsonify({"error": msg}), 413
    flash(msg, "error")
    return redirect(request.referrer or url_for("report_analyzer_page"))


def login_required(view_func):
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        user = current_user()
        if user is None:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required."}), 401
            flash("Please log in to continue.", "error")
            return redirect(url_for("login_page"))
        return view_func(*args, **kwargs)

    return wrapped_view


def _build_dashboard_insights(profile: dict[str, str], recent_reports: list[dict[str, Any]]) -> dict[str, Any]:
    lang = profile.get("preferred_language", "English")
    if lang not in MedicalAssistantService.LANGUAGE_CONFIG:
        lang = "English"
    cfg = MedicalAssistantService.LANGUAGE_CONFIG[lang]
    svc = MedicalAssistantService.__new__(MedicalAssistantService)
    raw = svc._build_insights_fallback(profile, recent_reports, lang)
    cards = [
        {"key": k, "title": cfg["insights_titles"][k], "content": raw[k]}
        for k in ("hydration", "nutrition", "activity", "sleep", "preventive")
    ]
    return {
        "language": lang,
        "cards": cards,
        "disclaimer": cfg["insights_disclaimer"],
    }


@app.get("/")
@login_required
def index() -> str:
    user = current_user()
    profile = _get_user_profile(user["id"])
    recent_reports = _list_user_reports(user["id"], limit=4)
    quick_insights = _build_dashboard_insights(profile, recent_reports)
    return render_template(
        "dashboard.html",
        current_user=user,
        profile=profile,
        recent_reports=recent_reports,
        quick_insights=quick_insights,
    )


@app.get("/assistant")
@app.get("/chat")
@login_required
def assistant_page() -> str:
    user = current_user()
    profile = _get_user_profile(user["id"])
    return render_template(
        "index.html",
        current_user=user,
        profile=profile,
    )


@app.get("/report-analyzer")
@login_required
def report_analyzer_page() -> str:
    user = current_user()
    profile = _get_user_profile(user["id"])
    recent_reports = _list_user_reports(user["id"], limit=5)
    return render_template(
        "report_analyzer.html",
        current_user=user,
        profile=profile,
        recent_reports=recent_reports,
        ocr_languages=get_report_service().available_ocr_languages(),
    )


@app.get("/medical-records")
@login_required
def medical_records_page() -> str:
    user = current_user()
    reports = _list_user_reports(user["id"], limit=100)
    return render_template(
        "medical_records.html",
        current_user=user,
        reports=reports,
    )


@app.get("/medical-records/<int:report_id>")
@login_required
def medical_record_detail(report_id: int) -> str:
    user = current_user()
    report = _get_user_report(user["id"], report_id)
    if not report:
        abort(404)
    return render_template(
        "report_detail.html",
        current_user=user,
        report=report,
    )


@app.get("/medical-records/<int:report_id>/file")
@login_required
def medical_record_file(report_id: int):
    user = current_user()
    report = _get_user_report(user["id"], report_id)
    if not report:
        abort(404)
    file_path = get_report_service().resolve_private_file(user["id"], report["stored_filename"])
    if not file_path:
        abort(404)
    download = request.args.get("download") == "1"
    return send_file(
        file_path,
        mimetype=report["mime_type"],
        as_attachment=download,
        download_name=report["original_filename"],
    )


def _run_report_analysis(
    validated: dict[str, Any],
    report_name: str,
    report_language_hint: str,
    preferred_language: str,
    profile: dict[str, str],
) -> tuple[dict[str, Any], str, str, str]:
    rep_svc = get_report_service()
    service = get_assistant_service()
    gemini_ready = hasattr(service, "has_gemini_configured") and service.has_gemini_configured()

    extracted_hint = ""
    detected_language = "English"
    extraction_method = "gemini"
    try:
        extracted = rep_svc.extract_text_and_language(
            validated["bytes"],
            validated["extension"],
            report_language_hint=report_language_hint,
        )
        extracted_hint = extracted["extracted_text"]
        detected_language = extracted["detected_language"]
        extraction_method = extracted["extraction_method"]
    except ReportProcessingError:
        if not gemini_ready:
            raise

    if gemini_ready:
        try:
            analysis = service.analyze_medical_report_file(
                file_bytes=validated["bytes"],
                mime_type=validated["mime_type"],
                preferred_language=preferred_language,
                report_language_hint=report_language_hint,
                report_name=report_name,
                extracted_text_hint=extracted_hint,
                patient_context=profile,
            )
            final_text = str(analysis.get("extracted_text") or extracted_hint)
            detected_language = str(analysis.get("report_language") or detected_language)
            method = "gemini" if not extracted_hint else f"gemini+{extraction_method}"
            return analysis, final_text, detected_language, method
        except GeminiTransientError:
            if not extracted_hint:
                raise
            analysis = service.analyze_medical_report(
                extracted_text=extracted_hint,
                report_language=detected_language,
                preferred_language=preferred_language,
                report_name=report_name,
                patient_context=profile,
            )
            return analysis, extracted_hint, detected_language, f"fallback+{extraction_method}"

    analysis = service.analyze_medical_report(
        extracted_text=extracted_hint,
        report_language=detected_language,
        preferred_language=preferred_language,
        report_name=report_name,
        patient_context=profile,
    )
    return analysis, extracted_hint, detected_language, extraction_method


@app.post("/medical-records/<int:report_id>/update")
@login_required
def update_medical_record(report_id: int):
    user = current_user()
    existing = _get_user_report(user["id"], report_id)
    if not existing:
        abort(404)

    new_name = _safe_text(request.form.get("report_name"), 140) or existing["report_name"]
    preferred_language = _safe_text(request.form.get("preferred_language"), 40) or existing["preferred_language"]
    report_language_hint = _safe_text(request.form.get("report_language"), 40) or "auto"
    uploaded = request.files.get("report_file")

    try:
        if uploaded and uploaded.filename:
            rep_svc = get_report_service()
            validated = rep_svc.validate_and_read_upload(uploaded)
            profile = _get_user_profile(user["id"])
            analysis, final_text, detected_language, _ = _run_report_analysis(
                validated=validated,
                report_name=new_name,
                report_language_hint=report_language_hint,
                preferred_language=preferred_language,
                profile=profile,
            )

            new_stored = rep_svc.save_private_file(user["id"], validated["bytes"], validated["extension"])
            _update_user_report(
                user_id=user["id"],
                report_id=report_id,
                report_name=new_name,
                original_filename=validated["original_filename"],
                stored_filename=new_stored,
                mime_type=validated["mime_type"],
                file_size=validated["file_size"],
                report_type=analysis["report_type"],
                report_language=detected_language,
                preferred_language=analysis["preferred_language"],
                extracted_text=final_text,
                analysis=analysis,
            )
            rep_svc.delete_private_file(user["id"], existing["stored_filename"])
            flash("Updated medical report and re-analyzed successfully.", "success")
        else:
            profile = _get_user_profile(user["id"])
            analysis = get_assistant_service().analyze_medical_report(
                extracted_text=existing["extracted_text"],
                report_language=existing["report_language"],
                preferred_language=preferred_language,
                report_name=new_name,
                patient_context=profile,
            )
            _update_user_report(
                user_id=user["id"],
                report_id=report_id,
                report_name=new_name,
                report_type=analysis["report_type"],
                preferred_language=analysis["preferred_language"],
                analysis=analysis,
            )
            flash("Report details and explanation updated.", "success")
    except ReportProcessingError as exc:
        flash(str(exc), "error")
    except Exception:
        flash("Unable to update the medical report right now. Please try again.", "error")

    return redirect(url_for("medical_record_detail", report_id=report_id))


@app.post("/medical-records/<int:report_id>/delete")
@login_required
def delete_medical_record(report_id: int):
    user = current_user()
    stored_filename = _delete_user_report(user["id"], report_id)
    if stored_filename is None:
        abort(404)
    get_report_service().delete_private_file(user["id"], stored_filename)
    flash("Medical report deleted from your private vault.", "success")
    return redirect(url_for("medical_records_page"))


@app.get("/health-insights")
@login_required
def health_insights_page() -> str:
    user = current_user()
    profile = _get_user_profile(user["id"])
    reports = _list_user_reports(user["id"], limit=6)
    insights = get_assistant_service().generate_health_insights(
        patient_context=profile,
        recent_reports=reports,
        recent_chat_summary=profile.get("recent_chat_summary", ""),
        language_preference=profile.get("preferred_language", "English"),
    )
    return render_template(
        "health_insights.html",
        current_user=user,
        profile=profile,
        reports=reports,
        insights=insights,
    )


@app.get("/about")
@login_required
def about() -> str:
    return render_template(
        "about.html",
        current_user=current_user(),
    )


@app.get("/emergency")
@login_required
def emergency() -> str:
    return render_template(
        "emergency.html",
        current_user=current_user(),
    )


@app.get("/summary")
@login_required
def summary_page() -> str:
    return render_template(
        "summary.html",
        current_user=current_user(),
    )


@app.get("/login")
def login_page() -> str:
    return render_template(
        "login.html",
        current_user=current_user(),
    )


@app.post("/login")
def login():
    email = _safe_text(request.form.get("email"), 180).lower()
    password = request.form.get("password", "")
    if not email or not password:
        flash("Email and password are required.", "error")
        return redirect(url_for("login_page"))

    connection = get_db_connection()
    try:
        user = connection.execute(
            "SELECT id, full_name, email, password_hash, location FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    finally:
        connection.close()

    if not user or not check_password_hash(user["password_hash"], password):
        flash("Invalid email or password.", "error")
        return redirect(url_for("login_page"))

    session["user_id"] = user["id"]
    flash("Logged in successfully.", "success")
    return redirect(url_for("index"))


@app.get("/register")
def register_page() -> str:
    return render_template(
        "register.html",
        current_user=current_user(),
    )


@app.post("/register")
def register():
    full_name = _safe_text(request.form.get("full_name"), 120)
    email = _safe_text(request.form.get("email"), 180).lower()
    password = request.form.get("password", "")
    location = _safe_text(request.form.get("location"), 180)
    if not full_name or not email or not password:
        flash("Name, email, and password are required.", "error")
        return redirect(url_for("register_page"))

    connection = get_db_connection()
    try:
        connection.execute(
            "INSERT INTO users (full_name, email, password_hash, location) VALUES (?, ?, ?, ?)",
            (full_name, email, generate_password_hash(password), location),
        )
        connection.commit()
    except sqlite3.IntegrityError:
        flash("This email is already registered.", "error")
        return redirect(url_for("register_page"))
    finally:
        connection.close()

    flash("Registration complete. Please log in.", "success")
    return redirect(url_for("login_page"))


@app.get("/logout")
@login_required
def logout():
    session.clear()
    flash("Logged out successfully.", "success")
    return redirect(url_for("index"))


@app.get("/hospital-finder")
@login_required
def hospital_finder() -> str:
    user = current_user()
    location = _safe_text(request.args.get("location"), 180)
    symptoms = _safe_text(request.args.get("symptoms"), 500)
    specialty = _safe_text(request.args.get("specialty"), 120)
    insights = location_service.search_healthcare(location, symptoms or specialty)
    map_query = insights["map_query"] if insights["center"] else (location or "hospital near me")
    return render_template(
        "hospital_finder.html",
        current_user=user,
        location=location,
        symptoms=symptoms,
        specialty=specialty,
        map_query=map_query,
        healthcare=insights,
    )


@app.get("/weather")
@login_required
def weather_page() -> str:
    user = current_user()
    profile = _get_user_profile(user["id"])
    location = _safe_text(request.args.get("location"), 180)
    lat_raw = request.args.get("lat")
    lon_raw = request.args.get("lon")
    lat = None
    lon = None
    if lat_raw is not None and lon_raw is not None:
        try:
            lat = float(lat_raw)
            lon = float(lon_raw)
        except ValueError:
            lat, lon = None, None

    if lat is not None and lon is not None:
        weather = location_service.get_weather(location=location, lat=lat, lon=lon)
    else:
        weather = location_service.get_weather(location)

    weather_precautions = _build_weather_precautions_safe(weather, profile.get("conditions", ""))
    return render_template(
        "weather.html",
        current_user=user,
        location=location,
        weather=weather,
        weather_precautions=weather_precautions,
    )


@app.get("/location-safety")
@login_required
def location_safety() -> str:
    location = _safe_text(request.args.get("locality"), 180) or _safe_text(request.args.get("location"), 180)
    return redirect(url_for("weather_page", location=location))


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "service": "sehat-meta"})


@app.get("/api/weather")
@login_required
def api_weather():
    user = current_user()
    profile = _get_user_profile(user["id"])
    location = _safe_text(request.args.get("location"), 180)
    lat_raw = request.args.get("lat")
    lon_raw = request.args.get("lon")
    lat = None
    lon = None
    if lat_raw is not None and lon_raw is not None:
        try:
            lat = float(lat_raw)
            lon = float(lon_raw)
        except ValueError:
            return jsonify({"error": "Invalid latitude or longitude."}), 400

    if not location and (lat is None or lon is None):
        return jsonify({"error": "Please enter a location or grant location access."}), 400

    weather = (
        location_service.get_weather(location=location, lat=lat, lon=lon)
        if (lat is not None and lon is not None)
        else location_service.get_weather(location)
    )
    if not weather or weather.get("error"):
        return jsonify(
            {
                "error": (weather or {}).get("error") or "Weather service is unavailable right now.",
                "weather": weather or {},
                "precautions": _build_weather_precautions_safe(weather or {}, profile.get("conditions", "")),
            }
        ), 503 if (weather or {}).get("unavailable") else 404

    precautions = _build_weather_precautions_safe(weather, profile.get("conditions", ""))
    return jsonify({"weather": weather, "precautions": precautions})


@app.get("/api/profile")
@login_required
def get_profile():
    user = current_user()
    return jsonify({"profile": _get_user_profile(user["id"])})


@app.post("/api/profile")
@login_required
def save_profile():
    user = current_user()
    data = request.get_json(silent=True) or {}
    age_group = _safe_text(data.get("age_group"), 80)
    conditions = _safe_text(data.get("conditions"), 500)
    medications = _safe_text(data.get("medications"), 500)
    focus = _safe_text(data.get("focus"), 120)
    preferred_language = _safe_text(data.get("preferred_language") or data.get("language"), 40) or "English"

    _upsert_user_profile(
        user_id=user["id"],
        age_group=age_group,
        conditions=conditions,
        medications=medications,
        care_focus=focus,
        preferred_language=preferred_language,
    )
    return jsonify({"status": "saved", "profile": _get_user_profile(user["id"])})


@app.post("/api/insights")
@login_required
def api_health_insights():
    user = current_user()
    data = request.get_json(silent=True) or {}
    language_preference = _safe_text(data.get("language"), 40) or _get_user_profile(user["id"]).get("preferred_language", "English")
    profile = _get_user_profile(user["id"])
    reports = _list_user_reports(user["id"], limit=6)
    try:
        insights = get_assistant_service().generate_health_insights(
            patient_context=profile,
            recent_reports=reports,
            recent_chat_summary=profile.get("recent_chat_summary", ""),
            language_preference=language_preference,
        )
        return jsonify({"insights": insights})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/reports/analyze")
@login_required
def api_analyze_report():
    user = current_user()
    uploaded = request.files.get("report_file")
    report_name = _safe_text(request.form.get("report_name"), 140)
    report_language_hint = _safe_text(request.form.get("report_language"), 40) or "auto"
    preferred_language = _safe_text(request.form.get("preferred_language"), 40) or "English"
    save_to_vault = str(request.form.get("save_to_vault", "true")).lower() != "false"

    try:
        rep_svc = get_report_service()
        validated = rep_svc.validate_and_read_upload(uploaded)
        profile = _get_user_profile(user["id"])
        final_name = report_name or os.path.splitext(validated["original_filename"])[0].replace("_", " ").replace("-", " ").title() or "Medical Report"
        analysis, final_text, detected_language, extraction_method = _run_report_analysis(
            validated=validated,
            report_name=final_name,
            report_language_hint=report_language_hint,
            preferred_language=preferred_language,
            profile=profile,
        )

        report_id = None
        if save_to_vault:
            stored_filename = rep_svc.save_private_file(user["id"], validated["bytes"], validated["extension"])
            report_id = _create_user_report(
                user_id=user["id"],
                report_name=final_name,
                original_filename=validated["original_filename"],
                stored_filename=stored_filename,
                mime_type=validated["mime_type"],
                file_size=validated["file_size"],
                report_type=analysis["report_type"],
                report_language=detected_language,
                preferred_language=analysis["preferred_language"],
                extracted_text=final_text,
                analysis=analysis,
            )

        return jsonify(
            {
                "report_id": report_id,
                "saved": save_to_vault,
                "report_name": final_name,
                "original_filename": validated["original_filename"],
                "report_type": analysis["report_type"],
                "report_language": detected_language,
                "preferred_language": analysis["preferred_language"],
                "extraction_method": extraction_method,
                "extracted_preview": final_text[:1500],
                "analysis": analysis,
            }
        )
    except ReportProcessingError as exc:
        return jsonify({"error": str(exc)}), 400
    except GeminiTransientError as exc:
        app.logger.warning("Report analysis temporary unavailability: %s", exc)
        return jsonify({"error": str(exc)}), 503
    except RuntimeError as exc:
        app.logger.warning("Report analysis runtime error: %s", exc)
        return jsonify({"error": str(exc)}), 502
    except Exception as exc:
        app.logger.warning("Report analysis unexpected error: %s", type(exc).__name__)
        return jsonify({"error": "Unable to analyze this medical report right now. Please try again."}), 500


@app.get("/api/reports")
@login_required
def api_list_reports():
    user = current_user()
    reports = _list_user_reports(user["id"], limit=100)
    sanitized = [
        {
            "id": r["id"],
            "report_name": r["report_name"],
            "original_filename": r["original_filename"],
            "report_type": r["report_type"],
            "report_language": r["report_language"],
            "preferred_language": r["preferred_language"],
            "file_size": r["file_size"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }
        for r in reports
    ]
    return jsonify({"reports": sanitized})


@app.get("/api/reports/<int:report_id>")
@login_required
def api_get_report(report_id: int):
    user = current_user()
    report = _get_user_report(user["id"], report_id)
    if not report:
        return jsonify({"error": "Report not found."}), 404
    return jsonify(
        {
            "report": {
                "id": report["id"],
                "report_name": report["report_name"],
                "original_filename": report["original_filename"],
                "report_type": report["report_type"],
                "report_language": report["report_language"],
                "preferred_language": report["preferred_language"],
                "extracted_text": report["extracted_text"],
                "analysis": report["analysis"],
                "created_at": report["created_at"],
                "updated_at": report["updated_at"],
            }
        }
    )


@app.post("/api/reports/<int:report_id>/reanalyze")
@login_required
def api_reanalyze_report(report_id: int):
    user = current_user()
    report = _get_user_report(user["id"], report_id)
    if not report:
        return jsonify({"error": "Report not found."}), 404

    data = request.get_json(silent=True) or {}
    preferred_language = _safe_text(data.get("preferred_language") or data.get("language"), 40) or "English"
    profile = _get_user_profile(user["id"])

    try:
        analysis = get_assistant_service().analyze_medical_report(
            extracted_text=report["extracted_text"],
            report_language=report["report_language"],
            preferred_language=preferred_language,
            report_name=report["report_name"],
            patient_context=profile,
        )
        _update_user_report(
            user_id=user["id"],
            report_id=report_id,
            report_type=analysis["report_type"],
            preferred_language=analysis["preferred_language"],
            analysis=analysis,
        )
        return jsonify({"report_id": report_id, "analysis": analysis})
    except Exception:
        return jsonify({"error": "Unable to translate or re-analyze this report right now."}), 500


@app.delete("/api/reports/<int:report_id>")
@login_required
def api_delete_report(report_id: int):
    user = current_user()
    stored_filename = _delete_user_report(user["id"], report_id)
    if stored_filename is None:
        return jsonify({"error": "Report not found."}), 404
    get_report_service().delete_private_file(user["id"], stored_filename)
    return jsonify({"status": "deleted", "report_id": report_id})


@app.post("/api/transcribe")
@login_required
def transcribe_audio():
    audio = request.files.get("audio")
    if not audio or not audio.filename:
        return jsonify({"error": "Audio file is required."}), 400
    language_preference = str(request.form.get("language", "auto")).strip() or "auto"

    try:
        transcript, detected_language = get_assistant_service().transcribe_audio(audio, language_preference)
        return jsonify({"transcript": transcript, "detected_language": detected_language})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/chat")
@login_required
def chat():
    user = current_user()
    data = request.get_json(silent=True) or {}
    user_message = str(data.get("message", "")).strip()
    if not user_message:
        return jsonify({"error": "Message is required."}), 400

    language_preference = str(data.get("language", "auto")).strip() or "auto"
    speak_response = bool(data.get("speak_response", True))
    conversation = _safe_messages(data.get("messages"))
    patient_context = {
        "age_group": _safe_text(data.get("age_group"), 80),
        "conditions": _safe_text(data.get("conditions"), 500),
        "medications": _safe_text(data.get("medications"), 500),
        "focus": _safe_text(data.get("focus"), 120),
    }

    # Persist patient context and latest question topic for personalized insights
    _upsert_user_profile(
        user_id=user["id"],
        age_group=patient_context["age_group"] or None,
        conditions=patient_context["conditions"] or None,
        medications=patient_context["medications"] or None,
        care_focus=patient_context["focus"] or None,
        preferred_language=language_preference if language_preference != "auto" else None,
        recent_chat_summary=user_message[:300],
    )

    try:
        service = get_assistant_service()
        response_payload = service.generate_medical_response(
            user_message=user_message,
            conversation=conversation,
            language_preference=language_preference,
            patient_context=patient_context,
        )

        audio_base64 = None
        audio_warning = None
        if speak_response:
            try:
                audio_bytes = service.synthesize_speech(
                    response_payload["speech_text"],
                    response_payload["language"],
                )
                audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")
            except Exception as exc:
                audio_warning = str(exc)

        return jsonify(
            {
                "reply": response_payload["reply"],
                "sections": response_payload["sections"],
                "language": response_payload["language"],
                "speech_text": response_payload["speech_text"],
                "is_urgent": bool(response_payload.get("is_urgent")),
                "audio_base64": audio_base64,
                "audio_mime_type": "audio/mpeg" if audio_base64 else None,
                "audio_warning": audio_warning,
                "safety_notice": (
                    "SEHAT META provides general educational guidance only. "
                    "For emergencies, severe symptoms, pregnancy concerns, or prescription decisions, "
                    "please contact a licensed doctor or emergency service immediately."
                ),
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/tts")
@login_required
def text_to_speech():
    data = request.get_json(silent=True) or {}
    text = _safe_text(data.get("text"), 4000)
    if not text:
        return jsonify({"error": "Text is required."}), 400
    language_preference = str(data.get("language", "auto")).strip() or "auto"

    try:
        audio_bytes = get_assistant_service().synthesize_speech(text, language_preference)
        audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")
        return jsonify({"audio_base64": audio_base64, "audio_mime_type": "audio/mpeg"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/chat-summary")
@login_required
def chat_summary():
    data = request.get_json(silent=True) or {}
    conversation = _safe_messages(data.get("messages"))
    if not conversation:
        return jsonify({"error": "Conversation history is required."}), 400

    patient_context = {
        "age_group": _safe_text(data.get("age_group"), 80),
        "conditions": _safe_text(data.get("conditions"), 500),
        "medications": _safe_text(data.get("medications"), 500),
        "focus": _safe_text(data.get("focus"), 120),
    }
    language_preference = str(data.get("language", "auto")).strip() or "auto"

    try:
        summary = get_assistant_service().generate_visit_summary(
            conversation=conversation,
            patient_context=patient_context,
            language_preference=language_preference,
        )
        return jsonify({"summary": summary})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    init_db()
    port = int(os.getenv("PORT", "5000"))
    print(f"SEHAT META is available at http://localhost:{port}")
    app.run(debug=True, host="0.0.0.0", port=port)
