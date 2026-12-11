import io
import json
import os
import shutil
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

import pymupdf
from PIL import Image, ImageDraw

import app as medi_app
from services.location_service import LocationInsightService
from services.openai_service import MedicalAssistantService
from services.report_service import MedicalReportService, ReportProcessingError


class FakeService:
    def transcribe_audio(self, uploaded_file, language_preference):
        return "test transcript", "English"

    def generate_medical_response(self, user_message, conversation, language_preference, patient_context):
        urgent = "chest pain" in user_message.lower()
        return {
            "language": language_preference if language_preference != "auto" else "English",
            "reply": "Advice\nTest",
            "speech_text": "Test speech",
            "is_urgent": urgent,
            "sections": [
                {"key": "answer", "title": "Advice", "icon": "Answer", "content": "Test"},
                {"key": "food", "title": "Food Advice", "icon": "Food", "content": "Soup"},
            ],
        }

    def synthesize_speech(self, text, language_preference="auto"):
        return b"fake-audio"

    def generate_visit_summary(self, conversation, patient_context, language_preference):
        return "Main Problem\nTest"

    def analyze_medical_report(
        self,
        extracted_text,
        report_language,
        preferred_language,
        report_name="",
        patient_context=None,
    ):
        real_svc = MedicalAssistantService.__new__(MedicalAssistantService)
        inspection = real_svc._inspect_report_text(extracted_text)
        target_lang = preferred_language if preferred_language in MedicalAssistantService.LANGUAGE_CONFIG else "English"
        titles = MedicalAssistantService.LANGUAGE_CONFIG[target_lang]["report_titles"]
        fallback = real_svc._build_report_fallback_sections(
            inferred_type=inspection["report_type"],
            flagged_lines=inspection["flagged_lines"],
            sample_lines=inspection["sample_lines"],
            report_language=report_language,
            target_language=target_lang,
        )
        sections = [
            {"key": k, "code": chr(65 + idx), "title": titles[k], "content": fallback[k]}
            for idx, k in enumerate(["overview", "understanding", "findings", "significance", "suggestions", "consultation"])
        ]
        sections.append(
            {
                "key": "disclaimer",
                "code": "G",
                "title": titles["disclaimer"],
                "content": MedicalAssistantService.LANGUAGE_CONFIG[target_lang]["report_disclaimer"],
            }
        )
        return {
            "report_type": inspection["report_type"],
            "report_language": report_language,
            "preferred_language": target_lang,
            "sections": sections,
            "summary_text": "\n\n".join(f"{s['title']}\n{s['content']}" for s in sections),
            "speech_text": ". ".join(s["content"] for s in sections),
            "detected_flags": inspection["flagged_lines"],
        }

    def generate_health_insights(
        self,
        patient_context,
        recent_reports,
        recent_chat_summary,
        language_preference="English",
    ):
        real_svc = MedicalAssistantService.__new__(MedicalAssistantService)
        target_lang = language_preference if language_preference in MedicalAssistantService.LANGUAGE_CONFIG else "English"
        cfg = MedicalAssistantService.LANGUAGE_CONFIG[target_lang]
        raw = real_svc._build_insights_fallback(patient_context, recent_reports, target_lang)
        cards = [{"key": k, "title": cfg["insights_titles"][k], "content": raw[k]} for k in ("hydration", "nutrition", "activity", "sleep", "preventive")]
        return {
            "language": target_lang,
            "cards": cards,
            "disclaimer": cfg["insights_disclaimer"],
            "speech_text": ". ".join(c["content"] for c in cards),
        }

    def generate_local_safety_guidance(self, locality, hazard):
        return {
            "title": hazard or "Risk",
            "locality": locality or "Area",
            "risks": ["Dust"],
            "care": ["Use a mask"],
        }


class FakeLocationService:
    def search_healthcare(self, location, symptoms):
        return {
            "center": {"lat": 17.4, "lon": 78.4, "display_name": location or "Hyderabad"},
            "specialty_query": "cardiologist",
            "consultation_reason": "Heart-related complaints usually need cardiology review.",
            "places": [
                {
                    "name": "Test Hospital",
                    "type": "hospital",
                    "specialty": "cardiology",
                    "opening_hours": "9 AM - 6 PM",
                    "phone": "1234567890",
                    "website": "",
                    "address": "Hyderabad",
                    "lat": 17.4,
                    "lon": 78.4,
                    "distance_km": 1.2,
                    "reason": "Suitable for specialist review.",
                }
            ],
            "map_query": "cardiologist near Hyderabad",
        }

    def search_local_risks(self, location):
        return {
            "center": {"lat": 17.4, "lon": 78.4, "display_name": location or "Industrial Area"},
            "risks": [{"name": "Test Dumpyard", "type": "dumpyard", "distance_km": 2.5}],
        }

    def get_weather(self, location="", lat=None, lon=None):
        label = location or (f"{lat}, {lon}" if lat is not None and lon is not None else "Hyderabad")
        return {
            "location": label,
            "condition": "Partly cloudy",
            "updated_at": "10 Dec 2026, 11:00 AM",
            "current": {
                "temperature_2m": 31,
                "apparent_temperature": 34,
                "relative_humidity_2m": 58,
                "wind_speed_10m": 16,
            },
            "today": {
                "max_temp": 34,
                "min_temp": 24,
                "rain_chance": 25,
            },
            "air_quality": {
                "us_aqi": 72,
                "pm2_5": 21.4,
                "pm10": 38.0,
                "level": "Moderate",
                "advice": "Air quality is acceptable.",
            },
        }

    def build_weather_precautions(self, weather):
        return ["Drink enough water and avoid strong afternoon sun."]


def _make_sample_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), text)
    return doc.tobytes()


def _make_sample_png(text: str) -> bytes:
    img = Image.new("RGB", (760, 220), "white")
    draw = ImageDraw.Draw(img)
    draw.text((24, 32), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FlaskAppTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="sehat_meta_test_")
        self._orig_db_path = medi_app.DATABASE_PATH
        medi_app.DATABASE_PATH = os.path.join(self.temp_dir, "test_sehat_meta.db")
        medi_app.app.config["TESTING"] = True
        medi_app.app.config["ENFORCE_CSRF_IN_TESTS"] = False
        medi_app.app.config["UPLOAD_FOLDER"] = os.path.join(self.temp_dir, "uploads")
        medi_app.report_service = None
        medi_app.assistant_service = FakeService()
        medi_app.location_service = FakeLocationService()
        medi_app.init_db()
        self.client = medi_app.app.test_client()

    def tearDown(self):
        medi_app.DATABASE_PATH = self._orig_db_path
        medi_app.report_service = None
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def register_and_login(self, email="test@example.com", full_name="Test User"):
        self.client.post(
            "/register",
            data={
                "full_name": full_name,
                "email": email,
                "password": "password123",
                "location": "Hyderabad",
            },
            follow_redirects=True,
        )
        return self.client.post(
            "/login",
            data={"email": email, "password": "password123"},
            follow_redirects=True,
        )

    def test_health_route(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "ok")
        self.assertEqual(response.json["service"], "sehat-meta")

    def test_legacy_stylesheet_alias(self):
        response = self.client.get("/static/style.css")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"/static/css/styles.css", response.data)
        response.close()

    def test_about_page(self):
        self.register_and_login()
        response = self.client.get("/about")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Why SEHAT META exists", response.data)
        self.assertIn(b"Understand Your Health. Live Better.", response.data)

    def test_dashboard_and_assistant_pages(self):
        self.register_and_login()
        dash = self.client.get("/")
        self.assertEqual(dash.status_code, 200)
        self.assertIn(b"WELCOME TO SEHAT META", dash.data)
        self.assertIn(b"Analyze Medical Report", dash.data)
        self.assertIn(b"My Medical Records", dash.data)
        self.assertIn(b"Your Health Insights", dash.data)

        assistant = self.client.get("/assistant")
        self.assertEqual(assistant.status_code, 200)
        self.assertIn(b"Gujarati", assistant.data)

    def test_summary_page(self):
        self.register_and_login()
        response = self.client.get("/summary")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Doctor Summary", response.data)

    def test_login_and_register_pages(self):
        register_response = self.client.get("/register")
        login_response = self.client.get("/login")
        self.assertEqual(register_response.status_code, 200)
        self.assertEqual(login_response.status_code, 200)
        self.assertIn(b"SEHAT META", login_response.data)

    def test_register_and_login_flow(self):
        login_response = self.register_and_login()
        self.assertEqual(login_response.status_code, 200)
        self.assertIn(b"Logged in successfully", login_response.data)

    def test_protected_pages_require_login(self):
        for route in ("/", "/assistant", "/report-analyzer", "/medical-records", "/health-insights"):
            response = self.client.get(route, follow_redirects=False)
            self.assertEqual(response.status_code, 302)
            self.assertIn("/login", response.headers["Location"])

    def test_location_pages(self):
        self.register_and_login()
        hospital_response = self.client.get("/hospital-finder?location=Hyderabad&symptoms=chest%20pain")
        weather_response = self.client.get("/weather?location=Hyderabad")
        weather_geo = self.client.get("/weather?lat=17.4&lon=78.4")
        legacy_response = self.client.get("/location-safety?locality=Industrial%20Area")
        self.assertEqual(hospital_response.status_code, 200)
        self.assertEqual(weather_response.status_code, 200)
        self.assertEqual(weather_geo.status_code, 200)
        self.assertEqual(legacy_response.status_code, 302)
        self.assertIn(b"Hospital and Doctor Finder", hospital_response.data)
        self.assertIn(b"Today Weather Guide", weather_response.data)
        self.assertIn(b"Test Hospital", hospital_response.data)
        self.assertIn(b"Drink enough water", weather_response.data)

        api_weather = self.client.get("/api/weather?lat=17.4&lon=78.4")
        self.assertEqual(api_weather.status_code, 200)
        self.assertEqual(api_weather.json["weather"]["current"]["temperature_2m"], 31)

    def test_chat_route_and_urgent_flag(self):
        self.register_and_login()
        response = self.client.post(
            "/api/chat",
            json={
                "message": "I have chest pain and fever",
                "language": "Gujarati",
                "speak_response": False,
                "messages": [],
                "age_group": "Adult",
                "conditions": "BP",
                "medications": "Amlodipine",
                "focus": "bp",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["language"], "Gujarati")
        self.assertTrue(response.json["is_urgent"])
        self.assertTrue(len(response.json["sections"]) >= 1)

    def test_tts_route(self):
        self.register_and_login()
        ok_resp = self.client.post("/api/tts", json={"text": "Hello patient", "language": "English"})
        self.assertEqual(ok_resp.status_code, 200)
        self.assertIn("audio_base64", ok_resp.json)
        bad_resp = self.client.post("/api/tts", json={"text": ""})
        self.assertEqual(bad_resp.status_code, 400)

    def test_summary_route(self):
        self.register_and_login()
        response = self.client.post(
            "/api/chat-summary",
            json={
                "language": "English",
                "messages": [{"role": "user", "content": "I have cough"}],
                "age_group": "Adult",
                "conditions": "Asthma",
                "medications": "Paracetamol",
                "focus": "symptoms",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("Main Problem", response.json["summary"])

    def test_transcribe_route(self):
        self.register_and_login()
        response = self.client.post(
            "/api/transcribe",
            data={"audio": (io.BytesIO(b"abc"), "recording.webm")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["transcript"], "test transcript")
        self.assertEqual(response.json["detected_language"], "English")

    def test_api_requires_login(self):
        for endpoint in ("/api/chat", "/api/reports/analyze", "/api/insights", "/api/profile"):
            response = self.client.post(endpoint, json={"message": "Hello"})
            self.assertEqual(response.status_code, 401)

    def test_pdf_and_image_report_analysis_vault_and_isolation(self):
        # User A uploads PDF report and gets Hindi explanation
        self.register_and_login(email="usera@example.com", full_name="User A")
        pdf_bytes = _make_sample_pdf(
            "Complete Blood Count\nHemoglobin: 10.2 g/dL (LOW) Ref: 12.0 - 16.0\nWBC: 7500 /uL"
        )
        resp = self.client.post(
            "/api/reports/analyze",
            data={
                "report_file": (io.BytesIO(pdf_bytes), "cbc_report.pdf"),
                "report_name": "December CBC",
                "report_language": "auto",
                "preferred_language": "Hindi",
                "save_to_vault": "true",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.json
        self.assertTrue(payload["saved"])
        self.assertIsNotNone(payload["report_id"])
        self.assertEqual(payload["report_language"], "English")
        self.assertEqual(payload["preferred_language"], "Hindi")
        self.assertEqual(payload["report_type"], "Complete Blood Count (CBC)")
        self.assertEqual(len(payload["analysis"]["sections"]), 7)
        report_id = payload["report_id"]

        # Verify image OCR upload also succeeds
        png_bytes = _make_sample_png("Blood Sugar Fasting: 148 mg/dL HIGH\nNormal: 70 - 99 mg/dL")
        img_resp = self.client.post(
            "/api/reports/analyze",
            data={
                "report_file": (io.BytesIO(png_bytes), "sugar_scan.png"),
                "report_name": "Sugar Scan",
                "report_language": "English",
                "preferred_language": "Gujarati",
                "save_to_vault": "true",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(img_resp.status_code, 200)
        self.assertEqual(img_resp.json["preferred_language"], "Gujarati")
        self.assertEqual(len(img_resp.json["analysis"]["sections"]), 7)

        # User A can view vault, detail, download file, and re-analyze
        vault_page = self.client.get("/medical-records")
        self.assertEqual(vault_page.status_code, 200)
        self.assertIn(b"December CBC", vault_page.data)

        file_resp = self.client.get(f"/medical-records/{report_id}/file")
        self.assertEqual(file_resp.status_code, 200)
        self.assertEqual(file_resp.headers.get("X-Content-Type-Options"), "nosniff")
        file_resp.close()

        reanalyze = self.client.post(
            f"/api/reports/{report_id}/reanalyze",
            json={"preferred_language": "Tamil"},
        )
        self.assertEqual(reanalyze.status_code, 200)
        self.assertEqual(reanalyze.json["analysis"]["preferred_language"], "Tamil")

        # User B must NEVER access User A's records
        self.client.get("/logout", follow_redirects=True)
        self.register_and_login(email="userb@example.com", full_name="User B")

        self.assertEqual(self.client.get(f"/medical-records/{report_id}").status_code, 404)
        self.assertEqual(self.client.get(f"/medical-records/{report_id}/file").status_code, 404)
        self.assertEqual(self.client.get(f"/api/reports/{report_id}").status_code, 404)
        self.assertEqual(
            self.client.post(f"/api/reports/{report_id}/reanalyze", json={"preferred_language": "English"}).status_code,
            404,
        )
        self.assertEqual(self.client.delete(f"/api/reports/{report_id}").status_code, 404)
        self.assertEqual(self.client.post(f"/medical-records/{report_id}/delete").status_code, 404)

        # User A logs back in, updates report, then deletes it cleanly
        self.client.get("/logout", follow_redirects=True)
        self.client.post("/login", data={"email": "usera@example.com", "password": "password123"}, follow_redirects=True)

        updated_pdf = _make_sample_pdf("Lipid Profile\nTotal Cholesterol: 230 mg/dL HIGH\nTarget: <200")
        upd_resp = self.client.post(
            f"/medical-records/{report_id}/update",
            data={
                "report_name": "Updated Lipid Report",
                "preferred_language": "Telugu",
                "report_language": "English",
                "report_file": (io.BytesIO(updated_pdf), "lipid.pdf"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(upd_resp.status_code, 200)
        self.assertIn(b"Updated Lipid Report", upd_resp.data)

        del_resp = self.client.delete(f"/api/reports/{report_id}")
        self.assertEqual(del_resp.status_code, 200)
        self.assertEqual(self.client.get(f"/api/reports/{report_id}").status_code, 404)

    def test_upload_validation_rejects_bad_files(self):
        self.register_and_login()
        # Disallowed extension
        r1 = self.client.post(
            "/api/reports/analyze",
            data={"report_file": (io.BytesIO(b"hello"), "notes.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r1.status_code, 400)

        # Spoofed PDF magic bytes
        r2 = self.client.post(
            "/api/reports/analyze",
            data={"report_file": (io.BytesIO(b"not really a pdf"), "fake.pdf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r2.status_code, 400)

        # Spoofed PNG magic bytes
        r3 = self.client.post(
            "/api/reports/analyze",
            data={"report_file": (io.BytesIO(b"not an image"), "fake.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r3.status_code, 400)

    def test_health_insights_and_profile_persistence(self):
        self.register_and_login()
        prof_resp = self.client.post(
            "/api/profile",
            json={
                "age_group": "Older adult",
                "conditions": "Diabetes, BP",
                "medications": "Metformin",
                "focus": "diabetes",
                "preferred_language": "Hindi",
            },
        )
        self.assertEqual(prof_resp.status_code, 200)
        self.assertEqual(prof_resp.json["profile"]["conditions"], "Diabetes, BP")

        ins_page = self.client.get("/health-insights")
        self.assertEqual(ins_page.status_code, 200)
        self.assertIn(b"Your Health Insights", ins_page.data)

        ins_api = self.client.post("/api/insights", json={"language": "English"})
        self.assertEqual(ins_api.status_code, 200)
        self.assertEqual(len(ins_api.json["insights"]["cards"]), 5)

    def test_csrf_enforcement(self):
        self.register_and_login()
        medi_app.app.config["ENFORCE_CSRF_IN_TESTS"] = True
        try:
            blocked = self.client.post("/api/profile", json={"age_group": "Adult"})
            self.assertEqual(blocked.status_code, 403)

            with self.client.session_transaction() as sess:
                token = sess.get("_csrf_token")
            allowed = self.client.post(
                "/api/profile",
                json={"age_group": "Adult"},
                headers={"X-CSRF-Token": token},
            )
            self.assertEqual(allowed.status_code, 200)
        finally:
            medi_app.app.config["ENFORCE_CSRF_IN_TESTS"] = False

    def test_location_service_handles_gateway_timeout(self):
        service = LocationInsightService()
        timeout_error = urllib.error.HTTPError(
            url="https://overpass-api.de/api/interpreter",
            code=504,
            msg="Gateway Timeout",
            hdrs=None,
            fp=None,
        )
        with patch("services.location_service.urllib.request.urlopen", side_effect=timeout_error):
            result = service.search_healthcare("Hyderabad", "chest pain")
        self.assertIsNone(result["center"])
        self.assertEqual(result["places"], [])

    def test_location_service_weather_precautions_and_unavailability(self):
        service = LocationInsightService()
        self.assertEqual(service.get_weather(""), {})
        precautions = service.build_weather_precautions(
            {
                "current": {"temperature_2m": 38, "apparent_temperature": 41, "relative_humidity_2m": 45, "wind_speed_10m": 25},
                "today": {"rain_chance": 70, "min_temp": 26, "max_temp": 40},
                "air_quality": {"us_aqi": 165, "level": "Unhealthy"},
            },
            conditions="Asthma",
        )
        combined = " ".join(precautions)
        self.assertIn("Hot weather", combined)
        self.assertIn("Rainy conditions", combined)
        self.assertIn("Air Quality Alert", combined)
        self.assertIn("Respiratory note", combined)

    def test_multilingual_script_detection_and_scanned_pdf(self):
        svc = MedicalReportService(os.path.join(self.temp_dir, "rep_test"))
        self.assertEqual(svc.detect_language("हिमोग्लोबिन रिपोर्ट सामान्य है"), "Hindi")
        self.assertEqual(svc.detect_language("હિમોગ્લોબિન રિપોર્ટ સામાન્ય છે"), "Gujarati")
        self.assertEqual(svc.detect_language("హీమోగ్లోబిన్ రిపోర్ట్ సాధారణం"), "Telugu")
        self.assertEqual(svc.detect_language("ஹீமோகுளோபின் அறிக்கை சாதாரணமானது"), "Tamil")
        self.assertEqual(svc.detect_language("Hemoglobin 13.5 g/dL"), "English")

        # Create a scanned (image-only) PDF and verify OCR extracts its text
        png_bytes = _make_sample_png("Thyroid Panel TSH: 6.8 uIU/mL HIGH Ref: 0.4 - 4.5")
        doc = pymupdf.open()
        page = doc.new_page(width=800, height=300)
        page.insert_image(pymupdf.Rect(20, 20, 780, 240), stream=png_bytes)
        scanned_pdf = doc.tobytes()

        extracted = svc.extract_text_and_language(scanned_pdf, ".pdf", "English")
        self.assertIn("TSH", extracted["extracted_text"].upper())
        self.assertEqual(extracted["extraction_method"], "ocr")

        # Ensure empty unreadable image raises ReportProcessingError
        blank = _make_sample_png("")
        with self.assertRaises(ReportProcessingError):
            svc.extract_text_and_language(blank, ".png", "English")

    def test_truncated_image_returns_400_not_500(self):
        self.register_and_login()
        valid_png = _make_sample_png("Hemoglobin 13.0 g/dL")
        truncated_png = valid_png[:60]
        resp = self.client.post(
            "/api/reports/analyze",
            data={"report_file": (io.BytesIO(truncated_png), "broken.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)

    def test_gemini_report_analysis_integration_and_placeholder_guard(self):
        svc = MedicalAssistantService.__new__(MedicalAssistantService)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "GEMINI_API_KEY"}, clear=False):
            self.assertFalse(svc.has_gemini_configured())
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-valid-format-key", "GEMINI_MODEL": "gemini-3.5-flash-lite"}, clear=False):
            self.assertTrue(svc.has_gemini_configured())
            self.assertEqual(svc.gemini_model_name(), "gemini-3.5-flash-lite")

            fake_response_payload = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "report_type": "Complete Blood Count (CBC)",
                                            "report_language": "English",
                                            "extracted_text": "Hemoglobin: 10.2 g/dL (LOW)",
                                            "overview": "This is a CBC blood report.",
                                            "understanding": "Hemoglobin carries oxygen in red blood cells.",
                                            "findings": "Hemoglobin: 10.2 g/dL is marked LOW.",
                                            "significance": "Low hemoglobin may indicate anemia; confirm with a doctor.",
                                            "suggestions": "Eat balanced iron-rich meals and stay hydrated.",
                                            "consultation": "Ask your doctor about follow-up blood checks.",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            }

            captured_calls = []

            class _FakeHttpxResp:
                status_code = 200

                def json(self):
                    return fake_response_payload

            class _FakeHttpxClient:
                def __init__(self, *args, **kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def post(self, url, headers=None, json=None):
                    captured_calls.append({"url": url, "headers": headers or {}, "json": json})
                    return _FakeHttpxResp()

            with patch("services.openai_service.httpx.Client", _FakeHttpxClient):
                res = svc.analyze_medical_report_file(
                    file_bytes=b"%PDF-1.4 sample",
                    mime_type="application/pdf",
                    preferred_language="Hindi",
                    report_name="Sample CBC",
                )
            self.assertEqual(res["analysis_engine"], "gemini")
            self.assertEqual(res["preferred_language"], "Hindi")
            self.assertEqual(len(res["sections"]), 7)
            self.assertIn("Hemoglobin: 10.2 g/dL", res["extracted_text"])
            self.assertEqual(captured_calls[0]["headers"].get("x-goog-api-key"), "test-valid-format-key")

            # Verify automatic failover from HTTP 503 on primary model to fallback Gemini model
            class _Fake503Resp:
                status_code = 503

                def json(self):
                    return {"error": {"code": 503, "message": "This model is currently experiencing high demand."}}

            failover_urls = []

            class _FakeFailoverClient:
                def __init__(self, *args, **kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def post(self, url, headers=None, json=None):
                    failover_urls.append(url)
                    if "gemini-3.5-flash-lite" in url:
                        return _Fake503Resp()
                    return _FakeHttpxResp()

            with patch("services.openai_service.httpx.Client", _FakeFailoverClient), patch("services.openai_service.time.sleep"):
                res2 = svc.analyze_medical_report_file(
                    file_bytes=b"%PDF-1.4 sample",
                    mime_type="application/pdf",
                    preferred_language="English",
                    report_name="Sample CBC",
                )
            self.assertEqual(res2["analysis_engine"], "gemini")
            self.assertTrue(any("gemini-3.5-flash-lite" in u for u in failover_urls))
            self.assertTrue(any("gemini-flash-lite-latest" in u for u in failover_urls))


if __name__ == "__main__":
    unittest.main()
