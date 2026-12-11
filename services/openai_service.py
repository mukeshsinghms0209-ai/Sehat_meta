import base64
import io
import json
import os
import re
import time
import urllib.parse
import urllib.request
from typing import Any, BinaryIO, Optional

import httpx
from openai import OpenAI


class GeminiTransientError(RuntimeError):
    """Raised when Gemini models are temporarily unavailable (e.g., HTTP 503/429/network)."""


class MedicalAssistantService:
    LANGUAGE_CONFIG = {
        "English": {
            "code": "en",
            "speech_locale": "en-IN",
            "advice_title": "Advice",
            "food_title": "Food Advice",
            "medicine_title": "Medicines",
            "warning_title": "Warning Signs",
            "doctor_title": "When to Visit Doctor",
            "summary_problem": "Main Problem",
            "summary_symptoms": "Symptoms",
            "summary_conditions": "Existing Conditions",
            "summary_medicines": "Current Medicines",
            "summary_questions": "Questions for Doctor",
            "follow_title": "Follow-up Questions",
            "report_titles": {
                "overview": "A. Report Overview",
                "understanding": "B. Understanding Your Results",
                "findings": "C. Important Findings",
                "significance": "D. Possible Health Significance",
                "suggestions": "E. Health Suggestions",
                "consultation": "F. Doctor Consultation",
                "disclaimer": "G. Important Disclaimer",
            },
            "report_disclaimer": (
                "This AI explanation is for general educational understanding only and cannot diagnose any condition "
                "or replace a qualified doctor. Please review the original laboratory report with a licensed healthcare professional."
            ),
            "insights_titles": {
                "hydration": "Hydration Reminder",
                "nutrition": "Healthy Food Suggestions",
                "activity": "Physical Activity Guidance",
                "sleep": "Sleep & Rest",
                "preventive": "Preventive & Doctor Reminders",
            },
            "insights_disclaimer": (
                "These general wellness suggestions are educational based on your shared profile and saved records. "
                "They are not personalized medical treatment. Never stop or change prescribed medicines without consulting your doctor."
            ),
            "fallback": {
                "answer": "This may be due to a common illness or irritation, but chat alone cannot confirm the exact cause.",
                "food": "Prefer warm water, light meals, soup, rice, dal, fruits, and enough fluids.",
                "medicine": "Do not start antibiotics or mix several medicines without checking with a doctor or pharmacist.",
                "warning": "Go for urgent help if there is chest pain, trouble breathing, confusion, severe dehydration, fainting, or symptoms getting rapidly worse.",
                "doctor": "Please visit a doctor if symptoms last more than a few days, become severe, or you have existing medical conditions.",
            },
        },
        "Hindi": {
            "code": "hi",
            "speech_locale": "hi-IN",
            "advice_title": "सलाह",
            "food_title": "खाने की सलाह",
            "medicine_title": "दवाइयों में सावधानी",
            "warning_title": "खतरे के संकेत",
            "doctor_title": "डॉक्टर को कब दिखाएं",
            "summary_problem": "मुख्य समस्या",
            "summary_symptoms": "लक्षण",
            "summary_conditions": "पहले से मौजूद बीमारियां",
            "summary_medicines": "चल रही दवाइयां",
            "summary_questions": "डॉक्टर से पूछने वाले सवाल",
            "follow_title": "अगले सवाल",
            "report_titles": {
                "overview": "A. रिपोर्ट का सारांश (Report Overview)",
                "understanding": "B. परिणामों की सरल समझ (Understanding Your Results)",
                "findings": "C. महत्वपूर्ण निष्कर्ष (Important Findings)",
                "significance": "D. संभावित स्वास्थ्य अर्थ (Possible Health Significance)",
                "suggestions": "E. सामान्य स्वास्थ्य सुझाव (Health Suggestions)",
                "consultation": "F. डॉक्टर से परामर्श (Doctor Consultation)",
                "disclaimer": "G. महत्वपूर्ण अस्वीकरण (Important Disclaimer)",
            },
            "report_disclaimer": (
                "यह AI व्याख्या केवल सामान्य जानकारी और समझ के लिए है। यह किसी बीमारी की पुष्टि या डॉक्टर की सलाह का विकल्प नहीं है। "
                "कृपया अपनी मूल रिपोर्ट योग्य डॉक्टर को अवश्य दिखाएं।"
            ),
            "insights_titles": {
                "hydration": "पानी और हाइड्रेशन",
                "nutrition": "संतुलित भोजन सुझाव",
                "activity": "हल्की शारीरिक गतिविधि",
                "sleep": "नींद और आराम",
                "preventive": "नियमित जांच व डॉक्टर सलाह",
            },
            "insights_disclaimer": (
                "ये सामान्य स्वास्थ्य सुझाव केवल आपकी जानकारी पर आधारित शैक्षिक मार्गदर्शन हैं, चिकित्सा उपचार नहीं। "
                "डॉक्टर की सलाह के बिना कोई भी दवा बंद या परिवर्तित न करें।"
            ),
            "fallback": {
                "answer": "यह सामान्य संक्रमण, जलन या किसी साधारण समस्या की वजह से हो सकता है, लेकिन केवल चैट से सही कारण तय नहीं किया जा सकता।",
                "food": "गुनगुना पानी, हल्का खाना, सूप, दाल, चावल, फल और पर्याप्त तरल लें।",
                "medicine": "डॉक्टर या फार्मासिस्ट से पूछे बिना एंटीबायोटिक शुरू न करें और कई दवाइयां साथ में न लें।",
                "warning": "सीने में दर्द, सांस लेने में तकलीफ, बेहोशी, बहुत ज्यादा कमजोरी, पानी की कमी या तेजी से बढ़ते लक्षण हों तो तुरंत मदद लें।",
                "doctor": "अगर लक्षण कुछ दिनों से ज्यादा रहें, ज्यादा गंभीर हों, या पहले से कोई बीमारी हो तो डॉक्टर को दिखाएं।",
            },
        },
        "Gujarati": {
            "code": "gu",
            "speech_locale": "gu-IN",
            "advice_title": "સલાહ",
            "food_title": "ખોરાકની સલાહ",
            "medicine_title": "દવાઓની સાવચેતી",
            "warning_title": "ચેતવણીના સંકેતો",
            "doctor_title": "ડૉક્ટરને ક્યારે મળવું",
            "summary_problem": "મુખ્ય સમસ્યા",
            "summary_symptoms": "લક્ષણો",
            "summary_conditions": "પહેલાંથી રહેલી બીમારીઓ",
            "summary_medicines": "હાલમાં ચાલતી દવાઓ",
            "summary_questions": "ડૉક્ટરને પૂછવાના પ્રશ્નો",
            "follow_title": "વધુ પ્રશ્નો",
            "report_titles": {
                "overview": "A. રિપોર્ટનો સારાંશ (Report Overview)",
                "understanding": "B. પરિણામોની સરળ સમજ (Understanding Your Results)",
                "findings": "C. મહત્વપૂર્ણ તારણો (Important Findings)",
                "significance": "D. સંભવિત આરોગ્ય અર્થ (Possible Health Significance)",
                "suggestions": "E. સામાન્ય આરોગ્ય સૂચનો (Health Suggestions)",
                "consultation": "F. ડૉક્ટર સાથે સલાહ (Doctor Consultation)",
                "disclaimer": "G. મહત્વપૂર્ણ સૂચના (Important Disclaimer)",
            },
            "report_disclaimer": (
                "આ AI સમજૂતી માત્ર સામાન્ય શૈક્ષણિક માહિતી માટે છે. તે તબીબી નિદાન કે યોગ્ય ડૉક્ટરની સલાહનો વિકલ્પ નથી. "
                "કૃપા કરીને તમારો મૂળ રિપોર્ટ લાયકાત ધરાવતા ડૉક્ટરને બતાવો."
            ),
            "insights_titles": {
                "hydration": "પાણી અને હાઇડ્રેશન",
                "nutrition": "આરોગ્યપ્રદ ખોરાકના સૂચનો",
                "activity": "હળવી શારીરિક પ્રવૃત્તિ",
                "sleep": "ઊંઘ અને આરામ",
                "preventive": "નિયમિત તપાસ અને ડૉક્ટર સલાહ",
            },
            "insights_disclaimer": (
                "આ સામાન્ય આરોગ્ય સૂચનો તમારી આપેલી માહિતી પર આધારિત શૈક્ષણિક માર્ગદર્શન છે, તબીબી સારવાર નથી. "
                "ડૉક્ટરને પૂછ્યા વગર ચાલુ દવાઓ બદલશો નહીં."
            ),
            "fallback": {
                "answer": "આ સામાન્ય ચેપ, બળતરા અથવા રોજિંદા આરોગ્ય કારણથી હોઈ શકે છે, પરંતુ માત્ર વાતચીતથી ચોક્કસ નિદાન થઈ શકે નહીં.",
                "food": "હૂંફાળું પાણી, હળવો ખોરાક, સૂપ, દાળ, ભાત, ફળો અને પૂરતું પ્રવાહી લો.",
                "medicine": "ડૉક્ટર કે ફાર્માસિસ્ટને પૂછ્યા વગર એન્ટિબાયોટિક શરૂ ન કરો અને એકસાથે વધારે દવાઓ ન લો.",
                "warning": "છાતીમાં દુખાવો, શ્વાસ લેવામાં તકલીફ, બેહોશી, વધુ પડતી નબળાઈ કે લક્ષણો ઝડપથી વધે તો તરત જ હોસ્પિટલ જાઓ.",
                "doctor": "જો લક્ષણો થોડા દિવસથી વધુ રહે, ગંભીર બને અથવા પહેલેથી કોઈ બીમારી હોય તો ડૉક્ટરની મુલાકાત લો.",
            },
        },
        "Telugu": {
            "code": "te",
            "speech_locale": "te-IN",
            "advice_title": "సలహా",
            "food_title": "ఆహార సూచనలు",
            "medicine_title": "మందుల జాగ్రత్త",
            "warning_title": "హెచ్చరిక లక్షణాలు",
            "doctor_title": "డాక్టర్‌ను ఎప్పుడు కలవాలి",
            "summary_problem": "ముఖ్య సమస్య",
            "summary_symptoms": "లక్షణాలు",
            "summary_conditions": "ఇప్పటికే ఉన్న ఆరోగ్య సమస్యలు",
            "summary_medicines": "ప్రస్తుతం వాడుతున్న మందులు",
            "summary_questions": "డాక్టర్‌ను అడగాల్సిన ప్రశ్నలు",
            "follow_title": "తర్వాతి ప్రశ్నలు",
            "report_titles": {
                "overview": "A. రిపోర్ట్ సారాంశం (Report Overview)",
                "understanding": "B. ఫలితాల సులభ వివరణ (Understanding Your Results)",
                "findings": "C. ముఖ్యమైన అంశాలు (Important Findings)",
                "significance": "D. ఆరోగ్యపరమైన సంభావ్య అర్థం (Possible Health Significance)",
                "suggestions": "E. సాధారణ ఆరోగ్య సూచనలు (Health Suggestions)",
                "consultation": "F. డాక్టర్ సంప్రదింపు (Doctor Consultation)",
                "disclaimer": "G. ముఖ్య గమనిక (Important Disclaimer)",
            },
            "report_disclaimer": (
                "ఈ AI వివరణ సాధారణ అవగాహన కోసం మాత్రమే. ఇది వైద్య నిర్ధారణ కాదు మరియు అర్హత కలిగిన డాక్టర్ సలహాకు ప్రత్యామ్నాయం కాదు. "
                "దయచేసి మీ అసలు రిపోర్ట్‌ను డాక్టర్‌కు చూపించండి."
            ),
            "insights_titles": {
                "hydration": "నీరు & హైడ్రేషన్",
                "nutrition": "ఆరోగ్యకరమైన ఆహార సూచనలు",
                "activity": "తేలికపాటి శారీరక శ్రమ",
                "sleep": "నిద్ర & విశ్రాంతి",
                "preventive": "ముందస్తు జాగ్రత్తలు & డాక్టర్ సలహా",
            },
            "insights_disclaimer": (
                "ఈ సూచనలు మీ వివరాల ఆధారంగా సాధారణ ఆరోగ్య అవగాహన కోసం మాత్రమే. వ్యక్తిగత వైద్య చికిత్స కాదు. "
                "డాక్టర్ సలహా లేకుండా మందులను మార్చకండి లేదా ఆపకండి."
            ),
            "fallback": {
                "answer": "ఇది సాధారణ ఇన్ఫెక్షన్, అలర్జీ లేదా చిన్న ఆరోగ్య సమస్య వల్ల ఉండవచ్చు, కానీ చాట్ ద్వారా ఖచ్చితమైన కారణం చెప్పలేము.",
                "food": "వెచ్చని నీరు, తేలికపాటి ఆహారం, సూప్, అన్నం, పప్పు, పండ్లు మరియు సరిపడా ద్రవాలు తీసుకోండి.",
                "medicine": "డాక్టర్ లేదా ఫార్మసిస్ట్‌ను అడగకుండా యాంటీబయోటిక్స్ మొదలు పెట్టకండి, పలుమందులు కలిపి వాడకండి.",
                "warning": "ఛాతి నొప్పి, శ్వాస ఇబ్బంది, మూర్ఛ, తీవ్రమైన బలహీనత, డీహైడ్రేషన్ లేదా లక్షణాలు త్వరగా పెరిగితే వెంటనే వైద్య సహాయం పొందండి.",
                "doctor": "లక్షణాలు కొన్ని రోజులకు మించి ఉంటే, తీవ్రమైతే లేదా ముందే ఆరోగ్య సమస్యలు ఉంటే డాక్టర్‌ను కలవండి.",
            },
        },
        "Tamil": {
            "code": "ta",
            "speech_locale": "ta-IN",
            "advice_title": "ஆலோசனை",
            "food_title": "உணவு பரிந்துரை",
            "medicine_title": "மருந்து கவனம்",
            "warning_title": "எச்சரிக்கை அறிகுறிகள்",
            "doctor_title": "எப்போது மருத்துவரை பார்க்க வேண்டும்",
            "summary_problem": "முக்கிய பிரச்சனை",
            "summary_symptoms": "அறிகுறிகள்",
            "summary_conditions": "ஏற்கனவே உள்ள நோய்கள்",
            "summary_medicines": "தற்போது எடுத்துக் கொண்டிருக்கும் மருந்துகள்",
            "summary_questions": "மருத்துவரிடம் கேட்க வேண்டிய கேள்விகள்",
            "follow_title": "அடுத்த கேள்விகள்",
            "report_titles": {
                "overview": "A. அறிக்கை சுருக்கம் (Report Overview)",
                "understanding": "B. முடிவுகளின் எளிய விளக்கம் (Understanding Your Results)",
                "findings": "C. முக்கிய கண்டறிதல்கள் (Important Findings)",
                "significance": "D. சாத்தியமான உடல்நல அர்த்தம் (Possible Health Significance)",
                "suggestions": "E. பொதுவான ஆரோக்கிய ஆலோசனைகள் (Health Suggestions)",
                "consultation": "F. மருத்துவர் ஆலோசனை (Doctor Consultation)",
                "disclaimer": "G. முக்கிய அறிவிப்பு (Important Disclaimer)",
            },
            "report_disclaimer": (
                "இந்த AI விளக்கம் பொதுவான கல்வி புரிதலுக்காக மட்டுமே. இது மருத்துவ நோயறிதல் அல்ல மற்றும் தகுதியான மருத்துவரின் ஆலோசனைக்கு மாற்றாகாது. "
                "உங்கள் அசல் அறிக்கையை மருத்துவரிடம் காண்பித்து ஆலோசனை பெறுங்கள்."
            ),
            "insights_titles": {
                "hydration": "நீர்ச்சத்து நினைவூட்டல்",
                "nutrition": "ஆரோக்கிய உணவு பரிந்துரைகள்",
                "activity": "எளிய உடற்பயிற்சி வழிகாட்டுதல்",
                "sleep": "தூக்கம் & ஓய்வு",
                "preventive": "முன்னெச்சரிக்கை & மருத்துவர் ஆலோசனை",
            },
            "insights_disclaimer": (
                "இந்த பொதுவான நல ஆலோசனைகள் உங்கள் தகவல்களின் அடிப்படையில் கல்விக்காக மட்டுமே; தனிப்பட்ட மருத்துவ சிகிச்சை அல்ல. "
                "மருத்துவர் ஆலோசனை இல்லாமல் மருந்துகளை மாற்றாதீர்கள்."
            ),
            "fallback": {
                "answer": "இது ஒரு சாதாரண தொற்று, எரிச்சல் அல்லது பொதுவான உடல்நல பிரச்சனையாக இருக்கலாம்; ஆனால் உரையாடலால் மட்டும் சரியான காரணத்தை உறுதி செய்ய முடியாது.",
                "food": "சூடான தண்ணீர், இலகு உணவு, சூப், சாதம், பருப்பு, பழங்கள் மற்றும் போதுமான திரவங்கள் எடுத்துக் கொள்ளுங்கள்.",
                "medicine": "மருத்துவர் அல்லது மருந்தாளர் அறிவுரை இல்லாமல் ஆன்டிபயாட்டிக் தொடங்காதீர்கள்; பல மருந்துகளை சேர்த்து உட்கொள்ளாதீர்கள்.",
                "warning": "மார்பு வலி, சுவாச பிரச்சனை, மயக்கம், கடுமையான பலவீனம், நீர்ச்சத்து குறைவு அல்லது விரைவாக மோசமாவது இருந்தால் உடனே மருத்துவ உதவி பெறுங்கள்.",
                "doctor": "அறிகுறிகள் சில நாட்களுக்கும் மேலாக நீடித்தால், கடுமையாயின் அல்லது முன்பிருந்த நோய்கள் இருந்தால் மருத்துவரை பார்க்கவும்.",
            },
        },
    }

    LOCATION_GUIDANCE = {
        "bone plate manufacturing": {
            "title": "Bone Plate Factory Area",
            "risks": [
                "Dust and metal particles may irritate lungs, eyes, and skin.",
                "Heavy noise may increase stress, headaches, and hearing strain.",
                "Truck movement and industrial waste may reduce local air quality.",
            ],
            "care": [
                "Use masks in dusty streets and keep windows closed during peak factory activity.",
                "Wash hands and face after outdoor exposure and avoid storing uncovered drinking water outside.",
                "Children, older adults, and asthma patients should avoid long exposure near factory gates.",
            ],
        },
        "dumpyard": {
            "title": "Dumpyard Area",
            "risks": [
                "Bad air, insects, smoke, and contaminated water can increase infection risk.",
                "Waste burning may worsen cough, wheezing, and throat irritation.",
                "Stagnant water can increase mosquito breeding.",
            ],
            "care": [
                "Use mosquito protection, keep food covered, and boil unsafe water when needed.",
                "Avoid outdoor activity when smoke or smell is strong.",
                "Seek medical advice early for repeated fever, skin rashes, breathing trouble, or stomach infection.",
            ],
        },
    }

    REPORT_TYPE_KEYWORDS = [
        (("hemoglobin", "rbc", "wbc", "platelet", "cbc", "complete blood", "hematocrit", "mcv"), "Complete Blood Count (CBC)"),
        (("cholesterol", "triglyceride", "hdl", "ldl", "vldl", "lipid"), "Lipid Profile"),
        (("hba1c", "glucose", "fasting blood sugar", "ppbs", "rbs", "blood sugar"), "Blood Sugar / Diabetes Panel"),
        (("tsh", "thyroid", "t3", "t4", "ft3", "ft4"), "Thyroid Function Test"),
        (("bilirubin", "sgot", "sgpt", "alt", "ast", "alkaline phosphatase", "liver", "lft"), "Liver Function Test (LFT)"),
        (("creatinine", "urea", "bun", "egfr", "uric acid", "kidney", "renal", "kft"), "Kidney Function Test (KFT)"),
        (("urine", "pus cells", "albumin", "urinalysis"), "Urine Examination"),
        (("vitamin d", "vitamin b12", "ferritin", "iron", "calcium"), "Vitamin & Mineral Panel"),
        (("rx", "prescription", "tab ", "cap ", "syrup", "tablet", "dosage"), "Prescription / Clinical Note"),
    ]

    DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
    GEMINI_FALLBACK_MODELS = (
        "gemini-3.5-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    )

    def __init__(self) -> None:
        base_url = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1").strip() or None
        api_key = os.getenv("OPENAI_API_KEY") or ("ollama" if base_url and "11434" in base_url else "")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured.")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.chat_model = os.getenv("OPENAI_CHAT_MODEL", "gemma3:1b")
        self.transcribe_model = os.getenv("OPENAI_TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe")
        self.tts_model = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
        self.tts_voice = os.getenv("OPENAI_TTS_VOICE", "alloy")

    def gemini_api_key(self) -> str:
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key or key.upper() in {"GEMINI_API_KEY", "YOUR_GEMINI_API_KEY", "YOUR-GEMINI-API-KEY"}:
            return ""
        return key

    def gemini_model_name(self) -> str:
        return os.getenv("GEMINI_MODEL", self.DEFAULT_GEMINI_MODEL).strip() or self.DEFAULT_GEMINI_MODEL

    def _gemini_candidate_models(self) -> list[str]:
        candidates: list[str] = []
        primary = self.gemini_model_name()
        if primary:
            candidates.append(primary)
        extra_env = os.getenv("GEMINI_FALLBACK_MODELS", "").strip()
        extras = [m.strip() for m in extra_env.split(",") if m.strip()] if extra_env else list(self.GEMINI_FALLBACK_MODELS)
        for model in extras:
            if model not in candidates:
                candidates.append(model)
        return candidates

    def has_gemini_configured(self) -> bool:
        return bool(self.gemini_api_key())

    def _call_gemini(self, parts: list[dict[str, Any]], max_tokens: int = 1600) -> str:
        api_key = self.gemini_api_key()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env.")

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }

        last_transient_error = "Gemini API is temporarily busy. Please try again shortly."
        candidates_models = self._gemini_candidate_models()

        with httpx.Client(timeout=28.0) as client:
            for idx, model_name in enumerate(candidates_models):
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(model_name, safe='.-_')}:generateContent"
                max_attempts = 2 if idx == 0 else 1
                for attempt in range(max_attempts):
                    try:
                        response = client.post(url, headers=headers, json=payload)
                    except httpx.TimeoutException:
                        last_transient_error = f"Gemini request timed out on {model_name}."
                        continue
                    except Exception:
                        last_transient_error = "Unable to reach Gemini API right now. Please check your internet connection."
                        continue

                    if response.status_code < 400:
                        data = response.json()
                        candidates = data.get("candidates") or []
                        if not candidates:
                            last_transient_error = "Gemini API returned no analysis candidates."
                            break
                        content_parts = candidates[0].get("content", {}).get("parts", [])
                        text_chunks = [str(p.get("text", "")) for p in content_parts if isinstance(p, dict) and p.get("text")]
                        combined = "\n".join(text_chunks).strip()
                        if combined:
                            return combined
                        last_transient_error = "Gemini API returned an empty response."
                        break

                    err_msg = f"HTTP {response.status_code}"
                    try:
                        parsed_err = response.json()
                        msg = parsed_err.get("error", {}).get("message")
                        if msg:
                            err_msg = f"HTTP {response.status_code}: {msg}"
                    except Exception:
                        pass
                    if api_key in err_msg:
                        err_msg = err_msg.replace(api_key, "[REDACTED]")

                    if response.status_code in {404, 429, 500, 502, 503, 504}:
                        last_transient_error = f"Gemini API request failed ({err_msg})."
                        if attempt == 0 and max_attempts > 1:
                            time.sleep(0.8)
                            continue
                        break

                    # Auth/bad request (400/401/403): fail immediately without masking invalid key
                    raise RuntimeError(f"Gemini API request failed ({err_msg}).")

        raise GeminiTransientError(last_transient_error)

    def _call_llm(self, messages: list[dict[str, str]], max_tokens: int = 900) -> str:
        """Query the configured OpenAI-compatible Ollama/Gemma endpoint safely."""
        try:
            completion = self.client.chat.completions.create(
                model=self.chat_model,
                messages=messages,
                temperature=0.2,
                max_tokens=max_tokens,
            )
            content = completion.choices[0].message.content if completion.choices else ""
            if content and content.strip():
                return content.strip()
        except Exception:
            pass

        response = self.client.responses.create(model=self.chat_model, input=messages)
        return (getattr(response, "output_text", "") or "").strip()

    def generate_medical_response(
        self,
        user_message: str,
        conversation: list[dict[str, str]],
        language_preference: str,
        patient_context: dict[str, str],
    ) -> dict[str, object]:
        target_language = self._resolve_language(language_preference, user_message)
        urgency_notice = self._detect_urgent_notice(user_message)
        is_urgent = "Possible emergency warning signs detected" in urgency_notice

        prompt = (
            "You are SEHAT META, a multilingual healthcare companion for everyday users. "
            "Never claim a confirmed diagnosis or cure, never prescribe medicine, and never tell users to stop prescribed drugs. "
            "If emergency symptoms appear (chest pain, breathing trouble, fainting, stroke, severe bleeding), instruct them to seek urgent medical care immediately without delay. "
            "Reply entirely in the target language. "
            "Return ONLY valid JSON with these exact keys: "
            "language, answer, food_advice, medicines, warning_signs, when_to_visit_doctor, follow_up_questions. "
            "Each value except follow_up_questions must be a concise plain string in the target language. "
            "follow_up_questions must be an array of up to 2 short strings."
        )

        input_parts: list[dict[str, str]] = [{"role": "system", "content": prompt}]
        input_parts.extend(conversation[-6:])
        input_parts.append(
            {
                "role": "user",
                "content": (
                    f"target_language: {target_language}\n"
                    f"user_message: {user_message}\n"
                    f"patient_age_group: {patient_context.get('age_group', '')}\n"
                    f"current_conditions: {patient_context.get('conditions', '')}\n"
                    f"current_medications: {patient_context.get('medications', '')}\n"
                    f"care_focus: {patient_context.get('focus', '')}\n"
                    f"urgent_notice: {urgency_notice}"
                ),
            }
        )

        try:
            raw_output = self._call_llm(input_parts, max_tokens=750)
            parsed = self._parse_structured_response(raw_output)
            if parsed and any(str(parsed.get(k, "")).strip() for k in ("answer", "food_advice", "warning_signs")):
                payload = self._build_payload_from_sections(parsed, target_language)
                payload["is_urgent"] = is_urgent
                return payload
        except Exception:
            pass

        payload = self._build_fallback_payload(user_message, patient_context, urgency_notice, target_language)
        payload["is_urgent"] = is_urgent
        return payload

    def analyze_medical_report_file(
        self,
        file_bytes: bytes,
        mime_type: str,
        preferred_language: str,
        report_language_hint: str = "auto",
        report_name: str = "",
        extracted_text_hint: str = "",
        patient_context: Optional[dict[str, str]] = None,
    ) -> dict[str, object]:
        """Analyze an uploaded PDF/JPG/PNG medical report directly using Gemini."""
        target_language = preferred_language if preferred_language in self.LANGUAGE_CONFIG else "English"
        config = self.LANGUAGE_CONFIG[target_language]
        titles = config["report_titles"]
        context = patient_context or {}

        instruction = (
            "You are SEHAT META, a safe multilingual medical report explainer for patients without medical training.\n"
            "Analyze the attached medical report document/image and follow strict medical safety rules:\n"
            "1. NEVER invent laboratory values, units, or reference ranges.\n"
            "2. Preserve original numbers, test names, and units exactly as shown in the report.\n"
            "3. NEVER diagnose a disease, prescribe medicine, or recommend changing prescribed treatment.\n"
            "4. Distinguish educational possibilities from confirmed medical diagnoses.\n"
            "5. In 'findings', only identify items explicitly marked abnormal, high, low, reactive, or outside the report's printed reference range.\n"
            "6. Write all explanatory sections strictly in target_language in simple, clear, respectful wording.\n"
            "7. Return ONLY valid JSON with exact keys:\n"
            "report_type, report_language, extracted_text, overview, understanding, findings, significance, suggestions, consultation.\n"
            f"target_language: {target_language}\n"
            f"report_language_hint: {report_language_hint}\n"
            f"report_name: {report_name or 'Medical Report'}\n"
            f"patient_age_group: {context.get('age_group', '')}\n"
            f"patient_conditions: {context.get('conditions', '')}"
        )
        if extracted_text_hint:
            instruction += f"\nadditional_text_hint:\n{extracted_text_hint[:2500]}"

        parts: list[dict[str, Any]] = [
            {"text": instruction},
            {
                "inlineData": {
                    "mimeType": mime_type,
                    "data": base64.b64encode(file_bytes).decode("ascii"),
                }
            },
        ]

        raw = self._call_gemini(parts, max_tokens=2000)
        parsed = self._parse_structured_response(raw)
        if not parsed:
            raise RuntimeError("Gemini returned an unreadable response format while analyzing the report.")

        extracted_text = self._clean_field(parsed, "extracted_text") or extracted_text_hint or "Analyzed directly by Gemini from uploaded medical report."
        detected_language = self._clean_field(parsed, "report_language")
        if detected_language not in self.LANGUAGE_CONFIG:
            detected_language = self._detect_input_language(extracted_text) or "English"

        inspection = self._inspect_report_text(extracted_text)
        fallback_sections = self._build_report_fallback_sections(
            inferred_type=inspection["report_type"],
            flagged_lines=inspection["flagged_lines"],
            sample_lines=inspection["sample_lines"],
            report_language=detected_language,
            target_language=target_language,
        )

        report_type = self._clean_field(parsed, "report_type") or inspection["report_type"]
        section_keys = ["overview", "understanding", "findings", "significance", "suggestions", "consultation"]
        sections: list[dict[str, str]] = []
        for idx, key in enumerate(section_keys):
            code = chr(ord("A") + idx)
            content = self._clean_field(parsed, key) or fallback_sections[key]
            sections.append({"key": key, "code": code, "title": titles[key], "content": content})

        sections.append(
            {
                "key": "disclaimer",
                "code": "G",
                "title": titles["disclaimer"],
                "content": config["report_disclaimer"],
            }
        )

        summary_text = "\n\n".join(f"{sec['title']}\n{sec['content']}" for sec in sections)
        speech_text = ". ".join(f"{sec['title']}: {sec['content']}" for sec in sections)

        return {
            "report_type": report_type,
            "report_language": detected_language,
            "preferred_language": target_language,
            "extracted_text": extracted_text[:15000],
            "sections": sections,
            "summary_text": summary_text,
            "speech_text": speech_text,
            "detected_flags": inspection["flagged_lines"],
            "analysis_engine": "gemini",
        }

    def analyze_medical_report(
        self,
        extracted_text: str,
        report_language: str,
        preferred_language: str,
        report_name: str = "",
        patient_context: Optional[dict[str, str]] = None,
    ) -> dict[str, object]:
        """Generate a safe, structured A-G multilingual explanation for extracted report text."""
        target_language = self._resolve_language(preferred_language, extracted_text)
        config = self.LANGUAGE_CONFIG[target_language]
        titles = config["report_titles"]
        context = patient_context or {}

        inspection = self._inspect_report_text(extracted_text)
        inferred_type = inspection["report_type"]
        flagged_lines = inspection["flagged_lines"]
        sample_lines = inspection["sample_lines"]

        truncated_text = re.sub(r"\n{3,}", "\n\n", extracted_text).strip()[:3200]
        system_prompt = (
            "You are SEHAT META, a safe AI healthcare report explainer for patients with no medical background. "
            "Follow strict medical safety rules:\n"
            "1. NEVER invent laboratory values, units, or reference ranges.\n"
            "2. Preserve original numbers and units from the report text.\n"
            "3. NEVER diagnose a disease, prescribe medicines, or recommend changing prescribed treatment.\n"
            "4. Distinguish general educational possibilities from confirmed medical diagnoses.\n"
            "5. Only list abnormal/high/low findings in important_findings if explicitly marked or outside printed ranges in the report text.\n"
            "6. Write every value strictly in the requested target_language using clear, respectful everyday wording.\n"
            "Return ONLY valid JSON with keys: report_type, overview, understanding, findings, significance, suggestions, consultation."
        )

        user_prompt = (
            f"target_language: {target_language}\n"
            f"detected_report_language: {report_language}\n"
            f"report_name: {report_name or inferred_type}\n"
            f"inferred_report_type: {inferred_type}\n"
            f"explicitly_flagged_lines: {json.dumps(flagged_lines, ensure_ascii=False)}\n"
            f"patient_age_group: {context.get('age_group', '')}\n"
            f"patient_conditions: {context.get('conditions', '')}\n"
            f"extracted_report_text:\n{truncated_text}"
        )

        parsed: Optional[dict[str, Any]] = None
        if self.has_gemini_configured():
            try:
                raw_gemini = self._call_gemini(
                    [{"text": f"{system_prompt}\n\n{user_prompt}"}],
                    max_tokens=1500,
                )
                parsed = self._parse_structured_response(raw_gemini)
            except Exception:
                parsed = None

        if not parsed:
            try:
                raw = self._call_llm(
                    [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                    max_tokens=1100,
                )
                parsed = self._parse_structured_response(raw)
            except Exception:
                parsed = None

        fallback_sections = self._build_report_fallback_sections(
            inferred_type=inferred_type,
            flagged_lines=flagged_lines,
            sample_lines=sample_lines,
            report_language=report_language,
            target_language=target_language,
        )

        report_type = self._clean_field(parsed, "report_type") or inferred_type
        section_keys = ["overview", "understanding", "findings", "significance", "suggestions", "consultation"]
        sections: list[dict[str, str]] = []
        for idx, key in enumerate(section_keys):
            code = chr(ord("A") + idx)
            content = self._clean_field(parsed, key) or fallback_sections[key]
            sections.append(
                {
                    "key": key,
                    "code": code,
                    "title": titles[key],
                    "content": content,
                }
            )

        sections.append(
            {
                "key": "disclaimer",
                "code": "G",
                "title": titles["disclaimer"],
                "content": config["report_disclaimer"],
            }
        )

        summary_text = "\n\n".join(f"{sec['title']}\n{sec['content']}" for sec in sections)
        speech_text = ". ".join(f"{sec['title']}: {sec['content']}" for sec in sections)

        return {
            "report_type": report_type,
            "report_language": report_language,
            "preferred_language": target_language,
            "sections": sections,
            "summary_text": summary_text,
            "speech_text": speech_text,
            "detected_flags": flagged_lines,
        }

    def generate_health_insights(
        self,
        patient_context: dict[str, str],
        recent_reports: list[dict[str, str]],
        recent_chat_summary: str,
        language_preference: str = "English",
    ) -> dict[str, object]:
        """Generate general educational wellness insights from stored user context & reports."""
        target_language = self._resolve_language(language_preference, recent_chat_summary)
        config = self.LANGUAGE_CONFIG[target_language]
        titles = config["insights_titles"]

        reports_brief = [
            f"{item.get('report_name', 'Report')} ({item.get('report_type', 'Medical Report')}, {item.get('created_at', '')})"
            for item in recent_reports[:5]
        ]

        system_prompt = (
            "You are SEHAT META providing general daily health & wellness insights. "
            "Use the patient's provided context, saved medical report summaries, and recent questions. "
            "NEVER prescribe medications, NEVER advise changing or stopping prescribed drugs, and NEVER frame suggestions as medical treatment. "
            "Reply strictly in target_language as valid JSON with keys: "
            "hydration, nutrition, activity, sleep, preventive."
        )
        user_prompt = (
            f"target_language: {target_language}\n"
            f"age_group: {patient_context.get('age_group', '')}\n"
            f"conditions: {patient_context.get('conditions', '')}\n"
            f"medications: {patient_context.get('medications', '')}\n"
            f"care_focus: {patient_context.get('focus', '')}\n"
            f"recent_reports: {json.dumps(reports_brief, ensure_ascii=False)}\n"
            f"recent_chat_notes: {recent_chat_summary[:800]}"
        )

        parsed: Optional[dict[str, Any]] = None
        try:
            raw = self._call_llm(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                max_tokens=700,
            )
            parsed = self._parse_structured_response(raw)
        except Exception:
            parsed = None

        fallback_map = self._build_insights_fallback(patient_context, recent_reports, target_language)
        cards: list[dict[str, str]] = []
        for key in ("hydration", "nutrition", "activity", "sleep", "preventive"):
            cards.append(
                {
                    "key": key,
                    "title": titles[key],
                    "content": self._clean_field(parsed, key) or fallback_map[key],
                }
            )

        speech_text = ". ".join(f"{c['title']}: {c['content']}" for c in cards) + ". " + config["insights_disclaimer"]
        return {
            "language": target_language,
            "cards": cards,
            "disclaimer": config["insights_disclaimer"],
            "speech_text": speech_text,
        }

    def generate_visit_summary(
        self,
        conversation: list[dict[str, str]],
        patient_context: dict[str, str],
        language_preference: str,
    ) -> str:
        target_language = self._resolve_language(
            language_preference,
            conversation[-1]["content"] if conversation else "",
        )

        try:
            summary_text = self._call_llm(
                [
                    {
                        "role": "system",
                        "content": (
                            "Create a short doctor-visit preparation summary in the target language. "
                            "Do not invent facts. Keep it simple and practical."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"target_language: {target_language}\n"
                            f"conversation: {conversation[-6:]}\n"
                            f"patient_age_group: {patient_context.get('age_group', '')}\n"
                            f"current_conditions: {patient_context.get('conditions', '')}\n"
                            f"current_medications: {patient_context.get('medications', '')}"
                        ),
                    },
                ],
                max_tokens=600,
            )
            if summary_text:
                return summary_text
        except Exception:
            pass

        return self._build_fallback_summary(conversation, patient_context, target_language)

    def generate_local_safety_guidance(self, locality: str, hazard: str) -> dict[str, object]:
        hazard_key = (hazard or "").strip().lower()
        guidance = self.LOCATION_GUIDANCE.get(hazard_key)
        if not guidance:
            guidance = {
                "title": hazard or "Local Environmental Risk",
                "risks": [
                    "Nearby industrial or waste activity may affect air, water, or daily hygiene.",
                    "Children, older adults, and people with asthma or weak immunity may be at higher risk.",
                ],
                "care": [
                    "Use masks in dusty or smoky streets and avoid outdoor exposure during peak pollution hours.",
                    "Keep drinking water covered and prefer medical review for repeated cough, rash, fever, or throat irritation.",
                ],
            }

        return {
            "title": guidance["title"],
            "locality": locality or "Selected locality",
            "risks": guidance["risks"],
            "care": guidance["care"],
        }

    def transcribe_audio(self, uploaded_file: BinaryIO, language_preference: str) -> tuple[str, str]:
        audio_bytes = uploaded_file.read()
        if not audio_bytes:
            raise ValueError("Uploaded audio is empty.")

        detected_language = self._resolve_language(language_preference, "")
        buffer = io.BytesIO(audio_bytes)
        buffer.name = uploaded_file.filename or "recording.webm"

        try:
            kwargs = {"model": self.transcribe_model, "file": buffer}
            language_code = self._language_code(detected_language)
            if language_preference != "auto" and language_code:
                kwargs["language"] = language_code
            transcript = self.client.audio.transcriptions.create(**kwargs)
            transcript_text = transcript.text.strip()
            return transcript_text, self._resolve_language(language_preference, transcript_text)
        except Exception as exc:
            raise RuntimeError(
                "Audio transcription is unavailable right now. You can still type your question."
            ) from exc

    def synthesize_speech(self, text: str, language_preference: str = "auto") -> bytes:
        target_language = self._resolve_language(language_preference, text)
        base_url = os.getenv("OPENAI_BASE_URL", "")
        is_local_ollama = "11434" in base_url
        if not is_local_ollama:
            try:
                speech_response = self.client.audio.speech.create(
                    model=self.tts_model,
                    voice=self.tts_voice,
                    input=text,
                    format="mp3",
                    instructions=(
                        f"Speak naturally in {target_language} with a warm, calm healthcare assistant tone. "
                        "Keep pronunciation clear for non-technical users."
                    ),
                )
                return speech_response.read()
            except Exception:
                pass

        language_code = self._language_code(target_language) or "en"
        try:
            return self._synthesize_fallback_tts(text, language_code)
        except Exception as fallback_exc:
            raise RuntimeError(
                "Voice playback is unavailable from the server right now. Browser voice will be used when possible."
            ) from fallback_exc

    def _split_tts_chunks(self, text: str, max_length: int = 180) -> list[str]:
        cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
        if not cleaned:
            return []

        sentences = re.split(r"(?<=[.!?।])\s+", cleaned)
        chunks: list[str] = []
        current = ""
        for sentence in sentences:
            part = sentence.strip()
            if not part:
                continue
            if len(part) > max_length:
                if current:
                    chunks.append(current)
                    current = ""
                words = part.split(" ")
                for word in words:
                    if len(current) + len(word) + 1 <= max_length:
                        current = f"{current} {word}".strip()
                    else:
                        if current:
                            chunks.append(current)
                        current = word[:max_length]
            elif len(current) + len(part) + 1 <= max_length:
                current = f"{current} {part}".strip()
            else:
                if current:
                    chunks.append(current)
                current = part
        if current:
            chunks.append(current)
        return chunks

    def _synthesize_fallback_tts(self, text: str, language_code: str) -> bytes:
        chunks = self._split_tts_chunks(text, max_length=180)
        if not chunks:
            raise ValueError("No text provided for speech synthesis.")

        audio_parts: list[bytes] = []
        for chunk in chunks[:15]:
            params = urllib.parse.urlencode(
                {
                    "ie": "UTF-8",
                    "client": "tw-ob",
                    "tl": language_code,
                    "q": chunk,
                }
            )
            url = f"https://translate.google.com/translate_tts?{params}"
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(request, timeout=12) as response:
                data = response.read()
                if data:
                    audio_parts.append(data)

        combined = b"".join(audio_parts)
        if not combined:
            raise RuntimeError("Empty audio response from fallback TTS.")
        return combined

    def _inspect_report_text(self, extracted_text: str) -> dict[str, Any]:
        lowered = (extracted_text or "").lower()
        report_type = "Medical Report"
        for keywords, label in self.REPORT_TYPE_KEYWORDS:
            if any(kw in lowered for kw in keywords):
                report_type = label
                break

        lines = [line.strip() for line in (extracted_text or "").splitlines() if line.strip()]
        flagged_lines: list[str] = []
        sample_lines: list[str] = []

        flag_pattern = re.compile(r"\b(high|low|abnormal|borderline|positive|reactive|critical)\b|\([hl]\)|\*", re.IGNORECASE)
        range_pattern = re.compile(r"(\d+(?:\.\d+)?)\s*(?:[a-zA-Z/%µμ^0-9]+)?[^0-9\n]{1,30}(\d+(?:\.\d+)?)\s*[-–to]+\s*(\d+(?:\.\d+)?)")

        for line in lines:
            if len(sample_lines) < 12 and len(line) > 3:
                sample_lines.append(line)

            if flag_pattern.search(line):
                if line not in flagged_lines:
                    flagged_lines.append(line)
                continue

            match = range_pattern.search(line)
            if match:
                try:
                    value = float(match.group(1))
                    low_bound = float(match.group(2))
                    high_bound = float(match.group(3))
                    if low_bound < high_bound and (value < low_bound or value > high_bound):
                        flagged_lines.append(f"{line} (outside printed range {low_bound}-{high_bound})")
                except ValueError:
                    pass

        return {
            "report_type": report_type,
            "flagged_lines": flagged_lines[:10],
            "sample_lines": sample_lines[:10],
        }

    def _clean_field(self, parsed: Optional[dict[str, Any]], key: str) -> str:
        if not isinstance(parsed, dict):
            return ""
        val = parsed.get(key)
        if isinstance(val, list):
            return "\n".join(f"• {str(x).strip()}" for x in val if str(x).strip())
        if isinstance(val, dict):
            return "\n".join(f"{k}: {v}" for k, v in val.items() if str(v).strip())
        return str(val or "").strip()

    def _build_report_fallback_sections(
        self,
        inferred_type: str,
        flagged_lines: list[str],
        sample_lines: list[str],
        report_language: str,
        target_language: str,
    ) -> dict[str, str]:
        preview_items = "\n".join(f"• {line}" for line in sample_lines[:6]) or "-"
        flagged_text = "\n".join(f"• {line}" for line in flagged_lines)

        templates = {
            "English": {
                "overview": f"This appears to be a {inferred_type} (detected report language: {report_language}). Key extracted lines include:\n{preview_items}",
                "understanding": "Laboratory and clinical reports compare your measured values against standard reference ranges printed by the lab. Exact interpretation depends on your symptoms, age, and medical history.",
                "findings": flagged_text if flagged_text else "No lines in the extracted text were explicitly marked as High, Low, or Abnormal. Please verify the printed values directly with your doctor.",
                "significance": "Out-of-range or flagged values are educational indicators for review and do not confirm a diagnosis on their own. Temporary factors such as hydration, timing, or recent illness can also affect results.",
                "suggestions": "Stay well hydrated, follow balanced home-cooked meals, get adequate rest, and avoid starting or stopping any medicine without medical advice.",
                "consultation": "• Which values in this report are most important for my current health?\n• Do I need any follow-up test or repeat check?\n• Should any diet, lifestyle, or current medicine schedule be adjusted?",
            },
            "Hindi": {
                "overview": f"यह संभवतः एक {inferred_type} रिपोर्ट है (रिपोर्ट की भाषा: {report_language})। निकाले गए मुख्य बिंदु:\n{preview_items}",
                "understanding": "लैब रिपोर्ट में आपके मापे गए मानों की तुलना प्रयोगशाला की सामान्य सीमा (रेफरेंस रेंज) से की जाती है। सही अर्थ आपके लक्षणों और स्वास्थ्य इतिहास पर निर्भर करता है।",
                "findings": flagged_text if flagged_text else "निकाले गए टेक्स्ट में स्पष्ट रूप से High, Low या Abnormal निशान नहीं मिले। कृपया डॉक्टर से मूल मानों की जांच अवश्य करवाएं।",
                "significance": "सीमा से बाहर के परिणाम केवल जांच के संकेत देते हैं, वे अपने आप किसी बीमारी की पुष्टि नहीं करते। पानी की कमी, भोजन का समय या हाल के संक्रमण से भी मान बदल सकते हैं।",
                "suggestions": "पर्याप्त साफ पानी पिएं, संतुलित और हल्का घर का भोजन लें, पर्याप्त आराम करें और डॉक्टर की सलाह के बिना कोई दवा न बदलें।",
                "consultation": "• इस रिपोर्ट में कौन से परिणाम मेरे लिए सबसे महत्वपूर्ण हैं?\n• क्या मुझे कोई और जांच या दोबारा टेस्ट कराने की जरूरत है?\n• क्या मुझे अपने खान-पान या चल रही दवाइयों में कोई बदलाव करना चाहिए?",
            },
            "Gujarati": {
                "overview": f"આ સંભવતઃ {inferred_type} રિપોર્ટ છે (રિપોર્ટની ભાષા: {report_language}). મુખ્ય વિગતો:\n{preview_items}",
                "understanding": "લેબ રિપોર્ટમાં તમારા પરીક્ષણના મૂલ્યોને લેબની સામાન્ય શ્રેણી (Reference Range) સાથે સરખાવવામાં આવે છે. ચોક્કસ અર્થ તમારા લક્ષણો અને તબીબી ઇતિહાસ પર આધારિત હોય છે.",
                "findings": flagged_text if flagged_text else "રિપોર્ટના લખાણમાં સ્પષ્ટપણે High, Low કે Abnormal નિશાન મળ્યા નથી. કૃપા કરીને મૂળ રિપોર્ટ ડૉક્ટર પાસે ચકાસાવો.",
                "significance": "સામાન્ય શ્રેણી બહારના મૂલ્યો માત્ર ડૉક્ટર સાથે ચર્ચા માટેના સંકેત છે, તે પોતે કોઈ રોગની ખાતરી આપતા નથી.",
                "suggestions": "પૂરતું શુદ્ધ પાણી પીઓ, સંતુલિત ઘરેલું ખોરાક લો, પૂરતો આરામ કરો અને ડૉક્ટરની સલાહ વિના દવા બદલશો નહીં.",
                "consultation": "• આ રિપોર્ટમાં કયા પરિણામો પર ખાસ ધ્યાન આપવું જોઈએ?\n• શું ફરીથી કોઈ ટેસ્ટ કરાવવાની જરૂર છે?\n• મારે ખોરાક કે દવાઓમાં કોઈ ફેરફાર કરવાની જરૂર છે?",
            },
            "Telugu": {
                "overview": f"ఇది {inferred_type} రిపోర్ట్‌గా కనిపిస్తోంది (గుర్తించిన భాష: {report_language}). ముఖ్యమైన వివరాలు:\n{preview_items}",
                "understanding": "ల్యాబ్ రిపోర్ట్‌లో మీ పరీక్షా విలువలను సాధారణ రిఫరెన్స్ పరిధులతో పోలుస్తారు. మీ లక్షణాలు మరియు ఆరోగ్య చరిత్ర ఆధారంగా డాక్టర్ ఖచ్చితమైన అర్థాన్ని చెబుతారు.",
                "findings": flagged_text if flagged_text else "ఈ రిపోర్ట్‌లో స్పష్టంగా High, Low లేదా Abnormal అని గుర్తించిన అంశాలు కనిపించలేదు. దయచేసి అసలు విలువలను డాక్టర్‌తో పరిశీలించండి.",
                "significance": "సాధారణ పరిధికి బయట ఉన్న విలువలు కేవలం సమీక్ష కోసం సూచనలు మాత్రమే; ఇవి నిర్ధారణ కాదు.",
                "suggestions": "తగినంత శుభ్రమైన నీరు తాగండి, సమతుల్య ఆహారం తీసుకోండి, తగినంత విశ్రాంతి పొందండి మరియు డాక్టర్ సలహా లేకుండా మందులు మార్చకండి.",
                "consultation": "• ఈ రిపోర్ట్‌లో ఏ ఫలితాలు ఎక్కువ ముఖ్యమైనవి?\n• మళ్లీ పరీక్షలు చేయించాల్సిన అవసరం ఉందా?\n• నా ఆహారం లేదా ప్రస్తుత మందుల్లో మార్పు అవసరమా?",
            },
            "Tamil": {
                "overview": f"இது ஒரு {inferred_type} அறிக்கையாகத் தெரிகிறது (கண்டறியப்பட்ட மொழி: {report_language}). முக்கிய வரிகள்:\n{preview_items}",
                "understanding": "ஆய்வக அறிக்கையில் உங்கள் பரிசோதனை மதிப்புகள் சாதாரண வரம்புகளுடன் ஒப்பிடப்படுகின்றன. உங்கள் அறிகுறிகள் மற்றும் மருத்துவ வரலாற்றைப் பொறுத்து மருத்துவர் சரியான விளக்கம் அளிப்பார்.",
                "findings": flagged_text if flagged_text else "பிரித்தெடுக்கப்பட்ட உரையில் High, Low அல்லது Abnormal என வெளிப்படையாகக் குறிக்கப்பட்டவை இல்லை. மருத்துவரிடம் அசல் மதிப்புகளை சரிபார்க்கவும்.",
                "significance": "வரம்பிற்கு வெளியே உள்ள மதிப்புகள் மருத்துவரிடம் கலந்தாலோசிக்க வேண்டிய குறிப்புகள் மட்டுமே; இவை நோயறிதல் அல்ல.",
                "suggestions": "போதுமான சுத்தமான தண்ணீர் குடியுங்கள், சத்தான எளிய உணவு எடுத்துக்கொள்ளுங்கள், நன்றாக ஓய்வெடுங்கள்; மருத்துவர் ஆலோசனை இன்றி மருந்துகளை மாற்றாதீர்கள்.",
                "consultation": "• இந்த அறிக்கையில் எந்த முடிவுகள் மிகவும் முக்கியமானவை?\n• மீண்டும் ஏதேனும் பரிசோதனை செய்ய வேண்டுமா?\n• உணவு முறை அல்லது தற்போதைய மருந்துகளில் மாற்றம் தேவையா?",
            },
        }
        return templates.get(target_language, templates["English"])

    def _build_insights_fallback(
        self,
        patient_context: dict[str, str],
        recent_reports: list[dict[str, str]],
        target_language: str,
    ) -> dict[str, str]:
        age_group = patient_context.get("age_group", "")
        conditions = patient_context.get("conditions", "")
        medications = patient_context.get("medications", "")
        has_reports = len(recent_reports) > 0

        cond_lower = conditions.lower()
        hydration_extra = " Pay special attention to steady fluids if weather is warm."
        nutrition_extra = " Favor fresh vegetables, whole grains, dal, and low-excess-salt/sugar meals."
        activity_extra = " Aim for gentle daily walking or light stretching appropriate to your comfort."
        if "diabetes" in cond_lower:
            nutrition_extra = " Prefer balanced high-fiber meals, whole grains, and steady meal timings while limiting sugary drinks."
        if "bp" in cond_lower or "pressure" in cond_lower:
            nutrition_extra = " Keep added table salt moderate and include potassium-rich fruits and vegetables unless restricted by your doctor."
        if "older adult" in age_group.lower():
            activity_extra = " Light, joint-friendly movement such as short daily walks and balance care helps maintain mobility."

        preventive_extra = (
            f"You have {len(recent_reports)} saved medical report(s) — share recent trends with your doctor during your next checkup."
            if has_reports
            else "Upload your recent lab reports to Sehat Meta to track findings and prepare questions for your doctor."
        )
        if medications:
            preventive_extra += f" Keep an updated list of your current medicines ({medications}) for every clinic visit."

        if target_language == "Hindi":
            return {
                "hydration": "दिन भर में पर्याप्त साफ पानी पिएं और तबीयत या मौसम के अनुसार तरल पदार्थों का ध्यान रखें।",
                "nutrition": "घर का बना संतुलित भोजन, ताजी सब्जियां, दाल, और कम तेल-नमक वाला खाना लें।",
                "activity": "अपनी क्षमता और उम्र के अनुसार रोज़ हल्की सैर या स्ट्रेचिंग करें।",
                "sleep": "रोज़ नियमित समय पर 7-8 घंटे की शांत नींद और पर्याप्त विश्राम लें।",
                "preventive": (
                    f"आपके {len(recent_reports)} मेडिकल रिकॉर्ड सुरक्षित हैं — अगली जांच में डॉक्टर को दिखाएं।"
                    if has_reports
                    else "अपनी स्वास्थ्य रिपोर्ट सेव करें ताकि डॉक्टर से परामर्श के समय सभी जानकारी एक साथ रहे।"
                ),
            }
        if target_language == "Gujarati":
            return {
                "hydration": "દિવસ દરમિયાન પૂરતું શુદ્ધ પાણી પીઓ અને ગરમી કે મુસાફરી દરમિયાન પ્રવાહીનું ધ્યાન રાખો.",
                "nutrition": "તાજા શાકભાજી, દાળ, અનાજ અને ઓછા તેલ-મીઠાવાળો ઘરેલું સંતુલિત ખોરાક લો.",
                "activity": "તમારી ઉંમર અને સુવિધા મુજબ દરરોજ હળવું ચાલવાનું અથવા હળવી કસરત કરો.",
                "sleep": "દરરોજ નિયમિત સમયે 7-8 કલાકની સારી ઊંઘ અને યોગ્ય આરામ લો.",
                "preventive": (
                    f"તમારી પાસે {len(recent_reports)} મેડિકલ રિપોર્ટ સેવ છે — ડૉક્ટરની મુલાકાત વખતે સાથે રાખો."
                    if has_reports
                    else "નિયમિત આરોગ્ય તપાસ માટે તમારા રિપોર્ટ અહીં સાચવો."
                ),
            }
        if target_language == "Telugu":
            return {
                "hydration": "రోజంతా సరిపడా శుభ్రమైన నీరు తాగండి మరియు ఎండ లేదా వేడిలో జాగ్రత్త తీసుకోండి.",
                "nutrition": "తాజా కూరగాయలు, పప్పులు, తృణధాన్యాలు మరియు తక్కువ నూనె-ఉప్పు ఉన్న ఇంటి భోజనం తీసుకోండి.",
                "activity": "మీ వయసు మరియు ఆరోగ్య పరిస్థితికి తగినట్లు ప్రతిరోజూ తేలికపాటి నడక చేయండి.",
                "sleep": "ప్రతిరోజూ సరైన సమయానికి 7-8 గంటల నాణ్యమైన నిద్ర మరియు విశ్రాంతి తీసుకోండి.",
                "preventive": (
                    f"మీ వద్ద {len(recent_reports)} మెడికల్ రిపోర్ట్‌లు ఉన్నాయి — డాక్టర్ సందర్శనలో చూపించండి."
                    if has_reports
                    else "డాక్టర్‌ను కలిసేటప్పుడు సులభంగా ఉండేందుకు మీ రిపోర్ట్‌లను ఇక్కడ భద్రపరచండి."
                ),
            }
        if target_language == "Tamil":
            return {
                "hydration": "நாள் முழுவதும் போதுமான சுத்தமான தண்ணீர் குடியுங்கள்; வெப்பமான நாட்களில் கூடுதல் கவனம் தேவை.",
                "nutrition": "புதிய காய்கறிகள், பருப்பு, முழு தானியங்கள் மற்றும் குறைந்த உப்பு-எண்ணெய் உள்ள வீட்டு உணவு உண்ணுங்கள்.",
                "activity": "உங்கள் வயது மற்றும் வசதிக்கு ஏற்ப தினமும் எளிய நடைப்பயிற்சி செய்யுங்கள்.",
                "sleep": "தினமும் ஒரே நேரத்தில் 7-8 மணி நேரம் ஆழ்ந்த தூக்கமும் ஓய்வும் எடுங்கள்.",
                "preventive": (
                    f"உங்களிடம் {len(recent_reports)} மருத்துவ அறிக்கைகள் சேமிக்கப்பட்டுள்ளன — மருத்துவர் சந்திப்பில் பகிருங்கள்."
                    if has_reports
                    else "மருத்துவர் ஆலோசனைக்கு உதவியாக உங்கள் மருத்துவ அறிக்கைகளை சேமியுங்கள்."
                ),
            }

        return {
            "hydration": f"Drink steady clean water throughout the day.{hydration_extra}",
            "nutrition": f"Focus on balanced, freshly prepared meals.{nutrition_extra}",
            "activity": f"Stay gently active in ways safe for your daily routine.{activity_extra}",
            "sleep": "Maintain a consistent sleep routine of 7-8 hours and rest when feeling fatigued.",
            "preventive": preventive_extra,
        }

    def _parse_structured_response(self, output_text: str) -> Optional[dict[str, object]]:
        if not output_text:
            return None

        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", output_text.strip(), flags=re.IGNORECASE)
        try:
            loaded = json.loads(cleaned)
            return loaded if isinstance(loaded, dict) else None
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start == -1 or end == -1 or end <= start:
                return None
            try:
                loaded = json.loads(cleaned[start : end + 1])
                return loaded if isinstance(loaded, dict) else None
            except json.JSONDecodeError:
                return None

    def _build_payload_from_sections(
        self,
        parsed: dict[str, object],
        target_language: str,
    ) -> dict[str, object]:
        config = self.LANGUAGE_CONFIG[target_language]
        follow_up_questions = parsed.get("follow_up_questions") or []
        if not isinstance(follow_up_questions, list):
            follow_up_questions = []

        sections = [
            {"key": "answer", "title": config["advice_title"], "icon": "Answer", "content": str(parsed.get("answer", "")).strip()},
            {"key": "food", "title": config["food_title"], "icon": "Food", "content": str(parsed.get("food_advice", "")).strip()},
            {"key": "medicine", "title": config["medicine_title"], "icon": "Medicine", "content": str(parsed.get("medicines", "")).strip()},
            {"key": "warning", "title": config["warning_title"], "icon": "Warning", "content": str(parsed.get("warning_signs", "")).strip()},
            {"key": "doctor", "title": config["doctor_title"], "icon": "Doctor", "content": str(parsed.get("when_to_visit_doctor", "")).strip()},
        ]
        if follow_up_questions:
            sections.append(
                {
                    "key": "questions",
                    "title": config["follow_title"],
                    "icon": "Questions",
                    "content": "\n".join(str(item).strip() for item in follow_up_questions if str(item).strip()),
                }
            )

        sections = [section for section in sections if section["content"]]
        return {
            "language": target_language,
            "reply": self._render_reply_text(sections),
            "sections": sections,
            "speech_text": self._render_speech_text(sections),
        }

    def _build_fallback_payload(
        self,
        user_message: str,
        patient_context: dict[str, str],
        urgency_notice: str,
        target_language: str,
    ) -> dict[str, object]:
        config = self.LANGUAGE_CONFIG[target_language]
        fallback = dict(config["fallback"])
        lowered = user_message.lower()

        if "fever" in lowered or "cough" in lowered or "throat" in lowered:
            if target_language == "English":
                fallback["answer"] = "This may be due to a viral throat or fever illness, but an exact diagnosis needs a doctor if symptoms continue."
                fallback["food"] = "Take warm water, soup, dal, soft rice, fruits, and easy-to-swallow foods. Avoid oily or very spicy food."
            elif target_language == "Hindi":
                fallback["answer"] = "यह वायरल बुखार या गले के संक्रमण जैसा हो सकता है, लेकिन लक्षण बने रहें तो डॉक्टर की जांच जरूरी है।"
                fallback["food"] = "गुनगुना पानी, सूप, दाल, नरम चावल, फल और आसानी से निगलने वाला खाना लें।"
            elif target_language == "Gujarati":
                fallback["answer"] = "આ વાયરલ તાવ કે ગળાના ચેપ જેવું હોઈ શકે છે, પરંતુ લક્ષણો ચાલુ રહે તો ડૉક્ટરની તપાસ જરૂરી છે."
                fallback["food"] = "હૂંફાળું પાણી, સૂપ, દાળ, નરમ ભાત, ફળો અને હળવો ખોરાક લો."
            elif target_language == "Telugu":
                fallback["answer"] = "ఇది వైరల్ జ్వరం లేదా గొంతు ఇన్ఫెక్షన్ కావచ్చు, కానీ లక్షణాలు కొనసాగితే డాక్టర్ పరీక్ష అవసరం."
                fallback["food"] = "వెచ్చని నీరు, సూప్, పప్పు, మృదువైన అన్నం, పండ్లు మరియు తేలికగా మింగగల ఆహారం తీసుకోండి."
            elif target_language == "Tamil":
                fallback["answer"] = "இது வைரஸ் காய்ச்சல் அல்லது தொண்டை தொற்று போன்றதாக இருக்கலாம்; ஆனால் அறிகுறிகள் நீடித்தால் மருத்துவர் பரிசோதனை அவசியம்."
                fallback["food"] = "சூடான தண்ணீர், சூப், பருப்பு, மென்மையான சாதம், பழங்கள் மற்றும் எளிதாக விழுங்கும் உணவு எடுத்துக் கொள்ளுங்கள்."

        if patient_context.get("conditions"):
            prefix = {
                "English": "Existing conditions noted",
                "Hindi": "पहले से मौजूद बीमारी",
                "Gujarati": "પહેલાંથી રહેલી બીમારી",
                "Telugu": "ఇప్పటికే ఉన్న ఆరోగ్య సమస్యలు",
                "Tamil": "ஏற்கனவே உள்ள நோய்கள்",
            }[target_language]
            fallback["medicine"] += f" {prefix}: {patient_context['conditions']}."

        if patient_context.get("medications"):
            prefix = {
                "English": "Current medicines",
                "Hindi": "चल रही दवाइयां",
                "Gujarati": "હાલની દવાઓ",
                "Telugu": "ప్రస్తుతం వాడుతున్న మందులు",
                "Tamil": "தற்போது எடுத்துக் கொள்ளும் மருந்துகள்",
            }[target_language]
            fallback["medicine"] += f" {prefix}: {patient_context['medications']}."

        if "Possible emergency warning signs detected" in urgency_notice:
            fallback["doctor"] = {
                "English": "URGENT WARNING: Possible emergency symptoms detected. Please go to the nearest hospital or call emergency services immediately.",
                "Hindi": "आपातकालीन चेतावनी: गंभीर खतरे के संकेत हो सकते हैं। कृपया तुरंत नजदीकी अस्पताल या आपातकालीन सेवा लें।",
                "Gujarati": "તાત્કાલિક ચેતવણી: ગંભીર લક્ષણો જણાય છે. કૃપા કરીને તરત જ નજીકની હોસ્પિટલ કે ઇમરજન્સી સેવાનો સંપર્ક કરો.",
                "Telugu": "అత్యవసర హెచ్చరిక: తీవ్రమైన లక్షణాలు ఉండవచ్చు. వెంటనే సమీపంలోని ఆసుపత్రికి వెళ్ళండి లేదా అత్యవసర సేవకు కాల్ చేయండి.",
                "Tamil": "அவசர எச்சரிக்கை: தீவிர அறிகுறிகள் இருக்கலாம். உடனடியாக அருகிலுள்ள மருத்துவமனைக்குச் செல்லுங்கள்.",
            }[target_language]

        sections = [
            {"key": "answer", "title": config["advice_title"], "icon": "Answer", "content": fallback["answer"]},
            {"key": "food", "title": config["food_title"], "icon": "Food", "content": fallback["food"]},
            {"key": "medicine", "title": config["medicine_title"], "icon": "Medicine", "content": fallback["medicine"]},
            {"key": "warning", "title": config["warning_title"], "icon": "Warning", "content": fallback["warning"]},
            {"key": "doctor", "title": config["doctor_title"], "icon": "Doctor", "content": fallback["doctor"]},
        ]
        return {
            "language": target_language,
            "reply": self._render_reply_text(sections),
            "sections": sections,
            "speech_text": self._render_speech_text(sections),
        }

    def _build_fallback_summary(
        self,
        conversation: list[dict[str, str]],
        patient_context: dict[str, str],
        target_language: str,
    ) -> str:
        config = self.LANGUAGE_CONFIG[target_language]
        last_user_message = ""
        for item in reversed(conversation):
            if item.get("role") == "user":
                last_user_message = item.get("content", "")
                break

        question_line = {
            "English": "What is the likely cause, what warning signs should I watch for, and which medicines or foods should I avoid?",
            "Hindi": "संभावित कारण क्या है, किन खतरे के संकेतों पर ध्यान देना चाहिए, और कौन सी दवा या खाना टालना चाहिए?",
            "Gujarati": "સંભવિત કારણ શું છે, કયા ચેતવણીના સંકેતો પર ધ્યાન આપવું અને કઈ દવા કે ખોરાક ટાળવો?",
            "Telugu": "సంభావ్య కారణం ఏమిటి, ఏ హెచ్చరిక లక్షణాలను గమనించాలి, ఏ మందులు లేదా ఆహారం తప్పించాలి?",
            "Tamil": "இது ஏற்படும் காரணம் என்ன, எந்த எச்சரிக்கை அறிகுறிகளை கவனிக்க வேண்டும், எந்த மருந்து அல்லது உணவை தவிர்க்க வேண்டும்?",
        }[target_language]

        return (
            f"{config['summary_problem']}\n{last_user_message or '-'}\n\n"
            f"{config['summary_symptoms']}\n{last_user_message or '-'}\n\n"
            f"{config['summary_conditions']}\n{patient_context.get('conditions') or '-'}\n\n"
            f"{config['summary_medicines']}\n{patient_context.get('medications') or '-'}\n\n"
            f"{config['summary_questions']}\n{question_line}"
        )

    def _render_reply_text(self, sections: list[dict[str, str]]) -> str:
        return "\n\n".join(f"{section['title']}\n{section['content']}" for section in sections)

    def _render_speech_text(self, sections: list[dict[str, str]]) -> str:
        return ". ".join(section["content"] for section in sections if section["content"])

    def _resolve_language(self, language_preference: str, text: str) -> str:
        if language_preference in self.LANGUAGE_CONFIG:
            return language_preference
        detected = self._detect_input_language(text)
        return detected or "English"

    def _language_code(self, language_name: str) -> Optional[str]:
        config = self.LANGUAGE_CONFIG.get(language_name)
        if not config:
            return None
        return str(config["code"])

    def _detect_input_language(self, text: str) -> Optional[str]:
        if not text:
            return None
        counts = {"Telugu": 0, "Tamil": 0, "Hindi": 0, "Gujarati": 0}
        for char in text:
            codepoint = ord(char)
            if 0x0C00 <= codepoint <= 0x0C7F:
                counts["Telugu"] += 1
            elif 0x0B80 <= codepoint <= 0x0BFF:
                counts["Tamil"] += 1
            elif 0x0A80 <= codepoint <= 0x0AFF:
                counts["Gujarati"] += 1
            elif 0x0900 <= codepoint <= 0x097F:
                counts["Hindi"] += 1
        top_lang, top_count = max(counts.items(), key=lambda item: item[1])
        if top_count > 0:
            return top_lang
        return "English"

    def _detect_urgent_notice(self, message: str) -> str:
        lowered = (message or "").lower()
        urgent_keywords = [
            "chest pain",
            "heart attack",
            "shortness of breath",
            "breathing trouble",
            "difficulty breathing",
            "unable to breathe",
            "stroke",
            "paralysis",
            "seizure",
            "fainting",
            "passed out",
            "unconscious",
            "severe bleeding",
            "heavy bleeding",
            "suicidal",
            "self harm",
            "overdose",
            "poison",
            "pregnant bleeding",
            "सीने में दर्द",
            "सांस लेने में तकलीफ",
            "છાતીમાં દુખાવો",
            "શ્વાસ લેવામાં તકલીફ",
            "ఛాతి నొప్పి",
            "శ్వాస ఇబ్బంది",
            "மார்பு வலி",
            "சுவாச பிரச்சனை",
        ]
        for keyword in urgent_keywords:
            if keyword in lowered:
                return "Possible emergency warning signs detected"
        return "No emergency keywords detected"
