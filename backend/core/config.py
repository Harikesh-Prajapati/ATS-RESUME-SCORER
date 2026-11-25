
import os
import logging
from pathlib import Path

from dotenv import load_dotenv


# =====================================================
# 1. LOAD ENVIRONMENT VARIABLES
# =====================================================

# Project root: two levels up from this file
# backend/core/config.py -> project root

_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"

load_dotenv(dotenv_path=_ENV_PATH, override=False)


logger = logging.getLogger("ats_resume_scorer")


# =====================================================
# 2. API METADATA
# =====================================================

APP_TITLE = "ATS RESUME ANALYZER API"

APP_VERSION = "1.0.0"

APP_DESCRIPTION = (
    "Analyze resumes against job descriptions "
    "using NLP, Machine Learning and OpenAI."
)


# =====================================================
# 3. CORS CONFIGURATION
# =====================================================

ALLOWED_ORIGINS = [
    "https://appapppy-ktwxupi73vqhjzweksze9d.streamlit.app"
]


# =====================================================
# 4. FILE CONFIGURATION
# =====================================================

MAX_FILE_SIZE_MB = 5

MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


# Supported MIME types

SUPPORTED_MIME_TYPES = {
    "application/pdf": "pdf",
    "application/msword": "doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
}


# Supported file extensions

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".doc",
    ".docx"
}


# =====================================================
# 5. SPACY CONFIGURATION
# =====================================================

SPACY_MODEL_PRIMARY = "en_core_web_md"

SPACY_MODEL_SECONDARY = "en_core_web_sm"


# =====================================================
# 6. SENTENCE TRANSFORMER CONFIGURATION
# =====================================================

SENTENCE_TRANSFORMER_MODEL = os.getenv(
    "SENTENCE_TRANSFORMER_MODEL",
    "all-MiniLM-L6-v2"
)


# =====================================================
# 7. ATS SCORE WEIGHTS
# =====================================================

SCORE_WEIGHTS = {
    "formatting": 20,
    "keywords": 25,
    "content": 25,
    "skill_validation": 15,
    "ats_compatibility": 15,
}


# =====================================================
# 8. JOB DESCRIPTION MATCHING WEIGHTS
# =====================================================

JD_KEYWORD_WEIGHT = 0.6

JD_SEMANTIC_WEIGHT = 0.4


# =====================================================
# 9. OPENAI CONFIGURATION
# =====================================================

OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY",
    ""
).strip()

OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-6.2-astra"
).strip()


# =====================================================
# 10. SUPABASE CONFIGURATION
# =====================================================

SUPABASE_URL = os.getenv(
    "SUPABASE_URL",
    ""
).strip()


# Backend secret key
# Never expose this key in frontend code.

SUPABASE_SERVICE_ROLE_KEY = os.getenv(
    "SUPABASE_SERVICE_ROLE_KEY",
    os.getenv("SUPABASE_KEY", "")
).strip()


# Backward compatibility with existing backend code

SUPABASE_KEY = SUPABASE_SERVICE_ROLE_KEY


# Public key for frontend authentication

SUPABASE_ANON_KEY = os.getenv(
    "SUPABASE_ANON_KEY",
    ""
).strip()


# JWT secret for legacy HS256 verification, if required

SUPABASE_JWT_SECRET = os.getenv(
    "SUPABASE_JWT_SECRET",
    ""
).strip()


# =====================================================
# 11. CONFIGURATION VALIDATION
# =====================================================

if not OPENAI_API_KEY:
    logger.warning("OPENAI_API_KEY is missing from .env")

if not SUPABASE_URL:
    logger.warning("SUPABASE_URL is missing from .env")

if not SUPABASE_KEY:
    logger.warning("SUPABASE_SERVICE_ROLE_KEY is missing from .env")


logger.info("ATS Resume Scorer configuration loaded successfully.")
