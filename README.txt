====================================================================
SEHAT META — Understand Your Health. Live Better.
Client Deliverable Guide (Windows 10 / 11)
====================================================================

How to set up and run on any Windows laptop:

1. Extract this entire folder to a location on your PC.

2. Double-click:  setup.bat
   What it does automatically (and skips anything already installed):
   - Checks for Python 3.9 - 3.13 (installs Python if missing)
   - Creates the Python virtual environment (.venv)
   - Installs dependencies from requirements.txt into .venv
   - Installs local OCR support (tesserocr + tessdata for English, Hindi, Gujarati, Telugu, Tamil)
   - Checks for Ollama (installs Ollama if missing)
   - Starts Ollama and pulls the gemma3:1b model (skips if already downloaded)
   - Creates .env configured for local Ollama (skips if .env exists)

3. Double-click:  run_app.bat
   What it does:
   - Ensures Ollama and gemma3:1b are ready
   - Runs app.py inside the .venv virtual environment
   - Automatically opens http://localhost:5000 in your browser

4. Register an account on the Login/Register page to access:
   - Main Dashboard
   - AI Health Assistant (voice & text in English, Hindi, Gujarati, Telugu, Tamil)
   - Medical Report Analyzer (PDF, JPG, JPEG, PNG with OCR & multilingual explanations)
   - My Medical Records (private user-isolated report vault)
   - Your Health Insights
   - Weather Health Guide (permission-based geolocation + AQI)
   - Hospital Finder & Doctor Visit Summary

Notes:
- To stop the server, press Ctrl+C in the run_app.bat window or close it.
- Keep the run_app.bat window open while using the application.
