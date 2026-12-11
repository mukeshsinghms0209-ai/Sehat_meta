import io
import os
import re
import uuid
from pathlib import Path
from typing import Any, Optional

import pymupdf
from PIL import Image, ImageEnhance, ImageOps
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


class ReportProcessingError(ValueError):
    """Raised when an uploaded medical report fails validation or cannot be processed."""


class MedicalReportService:
    ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}
    MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
    MAX_PDF_PAGES = 15

    TESSERACT_LANG_MAP = {
        "English": "eng",
        "Hindi": "hin",
        "Gujarati": "guj",
        "Telugu": "tel",
        "Tamil": "tam",
    }

    MIME_MAP = {
        ".pdf": "application/pdf",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
    }

    def __init__(self, upload_root: str, tessdata_dir: Optional[str] = None) -> None:
        self.upload_root = os.path.abspath(upload_root)
        os.makedirs(self.upload_root, exist_ok=True)
        default_tessdata = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tessdata")
        self.tessdata_dir = os.path.abspath(tessdata_dir or os.getenv("TESSDATA_DIR") or default_tessdata)
        self._rapid_ocr: Any = None

    def available_ocr_languages(self) -> list[str]:
        if not os.path.isdir(self.tessdata_dir):
            return []
        langs: list[str] = []
        for lang_name, code in self.TESSERACT_LANG_MAP.items():
            if os.path.isfile(os.path.join(self.tessdata_dir, f"{code}.traineddata")):
                langs.append(lang_name)
        return langs

    def validate_and_read_upload(self, file_storage: Optional[FileStorage]) -> dict[str, Any]:
        if not file_storage or not file_storage.filename:
            raise ReportProcessingError("Please select a medical report file (PDF, JPG, JPEG, or PNG).")

        raw_name = file_storage.filename.strip()
        ext = os.path.splitext(raw_name)[1].lower()
        if ext not in self.ALLOWED_EXTENSIONS:
            raise ReportProcessingError("Unsupported file format. Please upload a PDF, JPG, JPEG, or PNG file.")

        file_bytes = file_storage.read(self.MAX_FILE_BYTES + 1)
        if not file_bytes:
            raise ReportProcessingError("The uploaded file is empty.")
        if len(file_bytes) > self.MAX_FILE_BYTES:
            raise ReportProcessingError("File size exceeds the 10 MB limit. Please upload a smaller file.")

        self._verify_magic_and_structure(file_bytes, ext)

        safe_original = secure_filename(raw_name) or f"medical_report{ext}"
        if not os.path.splitext(safe_original)[1]:
            safe_original = f"{safe_original}{ext}"

        return {
            "original_filename": safe_original,
            "extension": ext,
            "mime_type": self.MIME_MAP.get(ext, "application/octet-stream"),
            "file_size": len(file_bytes),
            "bytes": file_bytes,
        }

    def save_private_file(self, user_id: int, file_bytes: bytes, extension: str) -> str:
        user_dir = self._user_dir(user_id)
        os.makedirs(user_dir, exist_ok=True)
        stored_filename = f"{uuid.uuid4().hex}{extension.lower()}"
        destination = os.path.realpath(os.path.join(user_dir, stored_filename))
        if not destination.startswith(os.path.realpath(user_dir) + os.sep):
            raise ReportProcessingError("Invalid storage path.")
        with open(destination, "wb") as handle:
            handle.write(file_bytes)
        return stored_filename

    def resolve_private_file(self, user_id: int, stored_filename: str) -> Optional[str]:
        if not stored_filename:
            return None
        user_dir = os.path.realpath(self._user_dir(user_id))
        candidate = os.path.realpath(os.path.join(user_dir, os.path.basename(stored_filename)))
        if not candidate.startswith(user_dir + os.sep):
            return None
        if not os.path.isfile(candidate):
            return None
        return candidate

    def delete_private_file(self, user_id: int, stored_filename: str) -> None:
        path = self.resolve_private_file(user_id, stored_filename)
        if path and os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass

    def extract_text_and_language(
        self,
        file_bytes: bytes,
        extension: str,
        report_language_hint: str = "auto",
    ) -> dict[str, Any]:
        ext = extension.lower()
        extraction_method = "text"
        if ext == ".pdf":
            text, extraction_method = self._extract_from_pdf(file_bytes, report_language_hint)
        else:
            text, extraction_method = self._extract_from_image_bytes(file_bytes, report_language_hint)

        cleaned_text = self._normalize_extracted_text(text)
        if len(cleaned_text) < 10:
            raise ReportProcessingError(
                "Could not extract readable text from this report. "
                "Please upload a clearer, well-lit image or a text-based PDF."
            )

        detected_language = self.detect_language(cleaned_text)
        return {
            "extracted_text": cleaned_text,
            "detected_language": detected_language,
            "extraction_method": extraction_method,
        }

    def detect_language(self, text: str) -> str:
        if not text:
            return "English"
        counts = {"Gujarati": 0, "Telugu": 0, "Tamil": 0, "Hindi": 0}
        for char in text:
            cp = ord(char)
            if 0x0A80 <= cp <= 0x0AFF:
                counts["Gujarati"] += 1
            elif 0x0C00 <= cp <= 0x0C7F:
                counts["Telugu"] += 1
            elif 0x0B80 <= cp <= 0x0BFF:
                counts["Tamil"] += 1
            elif 0x0900 <= cp <= 0x097F:
                counts["Hindi"] += 1

        top_lang, top_count = max(counts.items(), key=lambda item: item[1])
        if top_count >= 4:
            return top_lang
        return "English"

    def _user_dir(self, user_id: int) -> str:
        return os.path.join(self.upload_root, str(int(user_id)))

    def _verify_magic_and_structure(self, file_bytes: bytes, ext: str) -> None:
        if ext == ".pdf":
            if b"%PDF-" not in file_bytes[:32]:
                raise ReportProcessingError("The uploaded file is not a valid PDF document.")
            try:
                with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
                    if doc.needs_pass:
                        raise ReportProcessingError("This PDF is password-protected. Please upload an unlocked PDF or image.")
                    if doc.page_count < 1:
                        raise ReportProcessingError("The PDF document has no readable pages.")
            except ReportProcessingError:
                raise
            except Exception as exc:
                raise ReportProcessingError("The uploaded PDF appears corrupted or unreadable.") from exc
            return

        if ext == ".png" and not file_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ReportProcessingError("The uploaded file is not a valid PNG image.")
        if ext in {".jpg", ".jpeg"} and not file_bytes.startswith(b"\xff\xd8\xff"):
            raise ReportProcessingError("The uploaded file is not a valid JPG/JPEG image.")

        try:
            with Image.open(io.BytesIO(file_bytes)) as img:
                img.verify()
        except Exception as exc:
            raise ReportProcessingError("The uploaded image appears corrupted or unsupported.") from exc

    def _extract_from_pdf(self, pdf_bytes: bytes, report_language_hint: str) -> tuple[str, str]:
        page_texts: list[str] = []
        used_ocr = False
        used_pdf_text = False

        try:
            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
                if doc.needs_pass:
                    raise ReportProcessingError("This PDF is password-protected. Please upload an unlocked PDF or image.")
                total_pages = min(doc.page_count, self.MAX_PDF_PAGES)
                for page_index in range(total_pages):
                    page = doc.load_page(page_index)
                    embedded = (page.get_text("text") or "").strip()
                    alnum_count = sum(1 for ch in embedded if ch.isalnum())
                    if alnum_count >= 25:
                        page_texts.append(embedded)
                        used_pdf_text = True
                    else:
                        pix = page.get_pixmap(dpi=210, alpha=False)
                        img_bytes = pix.tobytes("png")
                        ocr_text, _ = self._extract_from_image_bytes(img_bytes, report_language_hint)
                        if ocr_text.strip():
                            page_texts.append(ocr_text.strip())
                            used_ocr = True
        except ReportProcessingError:
            raise
        except Exception as exc:
            raise ReportProcessingError("Could not read this PDF file. Please upload a clearer PDF or image.") from exc

        method = "pdf+ocr" if (used_pdf_text and used_ocr) else ("ocr" if used_ocr else "pdf_text")
        return "\n\n".join(page_texts), method

    def _extract_from_image_bytes(self, image_bytes: bytes, report_language_hint: str) -> tuple[str, str]:
        try:
            with Image.open(io.BytesIO(image_bytes)) as raw_img:
                img = ImageOps.exif_transpose(raw_img).convert("RGB")
                width, height = img.size
                if width < 1100:
                    scale = min(2.5, 1100.0 / max(width, 1))
                    img = img.resize((int(width * scale), int(height * scale)), Image.Resampling.LANCZOS)
                img = ImageEnhance.Contrast(img).enhance(1.25)
        except Exception as exc:
            raise ReportProcessingError("Could not decode this image file. Please try another JPG or PNG.") from exc

        tess_text = self._run_tesserocr(img, report_language_hint)
        if len(tess_text.strip()) >= 12:
            return tess_text, "tesseract_ocr"

        rapid_text = self._run_rapidocr(img)
        if len(rapid_text.strip()) >= len(tess_text.strip()):
            return rapid_text, "rapidocr"

        return tess_text, "tesseract_ocr"

    def _run_tesserocr(self, img: Image.Image, report_language_hint: str) -> str:
        try:
            import tesserocr
        except ImportError:
            return ""

        if not os.path.isdir(self.tessdata_dir):
            return ""

        available_files = {
            Path(p).stem for p in Path(self.tessdata_dir).glob("*.traineddata")
        }
        if not available_files:
            return ""

        lang_spec = self._build_tesseract_lang_spec(report_language_hint, available_files)
        if not lang_spec:
            return ""

        try:
            with tesserocr.PyTessBaseAPI(path=self.tessdata_dir, lang=lang_spec) as api:
                api.SetImage(img)
                return api.GetUTF8Text() or ""
        except Exception:
            # Retry with English alone if multi-script initialization fails
            if "eng" in available_files and lang_spec != "eng":
                try:
                    with tesserocr.PyTessBaseAPI(path=self.tessdata_dir, lang="eng") as api:
                        api.SetImage(img)
                        return api.GetUTF8Text() or ""
                except Exception:
                    return ""
            return ""

    def _build_tesseract_lang_spec(self, report_language_hint: str, available_files: set[str]) -> str:
        hint_code = self.TESSERACT_LANG_MAP.get(report_language_hint)
        if hint_code and hint_code in available_files:
            if hint_code == "eng":
                return "eng"
            return f"{hint_code}+eng" if "eng" in available_files else hint_code

        ordered = [code for code in ("eng", "hin", "guj", "tel", "tam") if code in available_files]
        return "+".join(ordered)

    def _run_rapidocr(self, img: Image.Image) -> str:
        try:
            if self._rapid_ocr is None:
                from rapidocr_onnxruntime import RapidOCR
                self._rapid_ocr = RapidOCR()

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            result, _ = self._rapid_ocr(buf.getvalue())
            if not result:
                return ""
            lines = [str(item[1]).strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
            return "\n".join(lines)
        except Exception:
            return ""

    def _normalize_extracted_text(self, text: str) -> str:
        if not text:
            return ""
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
        cleaned_lines = [line for line in lines if line]
        return "\n".join(cleaned_lines)[:15000]
