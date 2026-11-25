
import os
import json
import logging

from typing import Dict, Optional, Any
from dotenv import load_dotenv
from openai import OpenAI


# =====================================================
# CONFIGURATION
# =====================================================

load_dotenv()

logger = logging.getLogger("ats_resume_scorer")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-6.2-astra"
)

_client = None


# =====================================================
# OPENAI CLIENT
# =====================================================

def _get_client() -> OpenAI:

    global _client

    if _client is None:

        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY environment variable not set. "
                "Please configure it in your .env file."
            )

        _client = OpenAI(
            api_key=OPENAI_API_KEY,
            timeout=60.0,
            max_retries=2
        )

    return _client


# =====================================================
# RESUME SYSTEM PROMPT
# =====================================================

RESUME_SYSTEM_PROMPT = """
You are an expert ATS resume parser.

Your task is to extract accurate information from resumes.

Return ONLY a valid JSON object.

Do not include:
- Markdown formatting
- Code fences
- Explanations
- Additional text

Never invent information that is not present in the resume.
If information is missing, use null or an empty string
according to the requested JSON structure.
"""


# =====================================================
# RESUME USER PROMPT
# =====================================================

RESUME_USER_PROMPT = """Extract the following information from this resume.

Return the result using exactly this JSON structure:

{{
  "name": "full name",
  "email": "email address",
  "phone": "phone number",
  "linkedin": "LinkedIn URL if present, otherwise null",
  "github": "GitHub URL if present, otherwise null",

  "professional_summary": "the full text of the Summary, Profile, About Me, Objective, or Professional Summary section at the top of the resume. Copy the entire paragraph as written. If no such section exists, return an empty string.",

  "skills": ["list", "of", "skills"],

  "experience": [
    {{
      "job_title": "",
      "company": "",
      "start_date": "",
      "end_date": "",
      "duration_months": 0,
      "description": ""
    }}
  ],

  "education": [
    {{
      "degree": "",
      "institution": "",
      "year": ""
    }}
  ],

  "certifications": ["list of certifications"],

  "projects": [
    {{
      "title": "project name",
      "description": "what the project does and how it was built",
      "technologies": ["tech", "used"]
    }}
  ],

  "action_verbs": [
    "strong action verbs used in bullet points"
  ],

  "keywords": [
    "important keywords and phrases from the resume for ATS matching"
  ]
}}

IMPORTANT INSTRUCTIONS:

1. For duration_months, calculate the number of months
   between start_date and end_date.

2. If end_date is Present or Current, calculate the
   duration up to the current date.

3. For skills, extract ALL technical and soft skills
   mentioned anywhere in the resume.

4. For action_verbs, find verbs that start bullet points
   or describe achievements.

5. For keywords, extract important noun phrases,
   technical terms, and ATS-relevant terminology.

6. Do not invent missing information.

7. Return ONLY valid JSON.

Resume Text:

{raw_text}
"""


# =====================================================
# JOB DESCRIPTION SYSTEM PROMPT
# =====================================================

JD_SYSTEM_PROMPT = """
You are an expert job description parser.

Extract relevant information from job descriptions
for an Applicant Tracking System (ATS).

Return ONLY a valid JSON object.

Do not include Markdown, explanations, or code fences.
Never invent information that is not present.
"""


# =====================================================
# JOB DESCRIPTION USER PROMPT
# =====================================================

JD_USER_PROMPT = """Extract the following information from this job description.

Return the result using exactly this JSON structure:

{{
  "job_title": "",

  "required_skills": [
    "list of must-have skills"
  ],

  "preferred_skills": [
    "list of nice-to-have skills"
  ],

  "experience_required": "",

  "education_required": "",

  "key_responsibilities": [
    "list of responsibilities"
  ],

  "keywords": [
    "important keywords and phrases for ATS matching"
  ]
}}

IMPORTANT INSTRUCTIONS:

1. required_skills:
   Skills explicitly stated as required or must-have.

2. preferred_skills:
   Skills stated as preferred, nice-to-have, or bonus.

3. keywords:
   Extract all important terms an ATS system would match
   against, including skills, technologies, certifications,
   and domain-specific terms.

4. Do not invent missing information.

5. Return ONLY valid JSON.

Job Description Text:

{raw_text}
"""


# =====================================================
# OPENAI API CALL
# =====================================================

def _call_openai(
    client: OpenAI,
    system_prompt: str,
    user_prompt: str
) -> str:

    response = client.chat.completions.create(

        model=OPENAI_MODEL,

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        response_format={
            "type": "json_object"
        },

        max_completion_tokens=4096
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError(
            "OpenAI returned an empty response."
        )

    return content.strip()


# =====================================================
# JSON PARSER
# =====================================================

def _try_parse_json(text: str) -> Optional[Dict]:

    if not text:
        return None

    cleaned = text.strip()

    # Remove Markdown code fences if present
    if cleaned.startswith("```"):

        first_newline = cleaned.find("\n")

        if first_newline != -1:
            cleaned = cleaned[first_newline + 1:]

        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]

        cleaned = cleaned.strip()

    try:

        result = json.loads(cleaned)

        if isinstance(result, dict):
            return result

        return None

    except json.JSONDecodeError:

        logger.warning(
            "OpenAI returned invalid JSON."
        )

        return None


# =====================================================
# RESUME RESULT VALIDATION
# =====================================================

def _validate_resume_result(result: Dict) -> Dict:

    if not isinstance(result, dict):
        result = {}

    defaults = {

        "name": "",

        "email": None,

        "phone": None,

        "linkedin": None,

        "github": None,

        "professional_summary": "",

        "skills": [],

        "experience": [],

        "education": [],

        "certifications": [],

        "projects": [],

        "action_verbs": [],

        "keywords": []
    }

    for key, default in defaults.items():

        if key not in result or result[key] is None:
            result[key] = default

        if isinstance(default, list):

            if not isinstance(result[key], list):
                result[key] = default

    # Validate experience entries

    valid_experience = []

    for exp in result["experience"]:

        if not isinstance(exp, dict):
            continue

        exp_defaults = {

            "job_title": "",
            "company": "",
            "start_date": "",
            "end_date": "",
            "duration_months": 0,
            "description": ""
        }

        for key, default in exp_defaults.items():

            if key not in exp or exp[key] is None:
                exp[key] = default

        try:

            exp["duration_months"] = int(
                exp["duration_months"]
            )

        except (ValueError, TypeError):

            exp["duration_months"] = 0

        valid_experience.append(exp)

    result["experience"] = valid_experience

    # Validate education entries

    valid_education = []

    for edu in result["education"]:

        if not isinstance(edu, dict):
            continue

        edu.setdefault("degree", "")
        edu.setdefault("institution", "")
        edu.setdefault("year", "")

        valid_education.append(edu)

    result["education"] = valid_education

    # Validate project entries

    valid_projects = []

    for proj in result["projects"]:

        if not isinstance(proj, dict):
            continue

        proj.setdefault("title", "")
        proj.setdefault("description", "")
        proj.setdefault("technologies", [])

        if not isinstance(proj["technologies"], list):
            proj["technologies"] = []

        valid_projects.append(proj)

    result["projects"] = valid_projects

    return result


# =====================================================
# JOB DESCRIPTION RESULT VALIDATION
# =====================================================

def _validate_jd_result(result: Dict) -> Dict:

    if not isinstance(result, dict):
        result = {}

    defaults = {

        "job_title": "",

        "required_skills": [],

        "preferred_skills": [],

        "experience_required": "",

        "education_required": "",

        "key_responsibilities": [],

        "keywords": []
    }

    for key, default in defaults.items():

        if key not in result or result[key] is None:
            result[key] = default

        if isinstance(default, list):

            if not isinstance(result[key], list):
                result[key] = default

    return result


# =====================================================
# PARSE RESUME
# =====================================================

def parse_resume(raw_text: str) -> Dict:

    if not raw_text or not raw_text.strip():

        raise ValueError(
            "Resume text is empty."
        )

    client = _get_client()

    prompt = RESUME_USER_PROMPT.format(
        raw_text=raw_text
    )

    # First attempt

    raw_response = _call_openai(
        client,
        RESUME_SYSTEM_PROMPT,
        prompt
    )

    result = _try_parse_json(raw_response)

    if result is not None:

        logger.info(
            "Resume parsed successfully."
        )

        return _validate_resume_result(result)

    # Second attempt

    logger.warning(
        "OpenAI resume parsing returned invalid JSON. Retrying..."
    )

    strict_prompt = (
        "Return a valid JSON object matching the requested "
        "structure. Do not include any explanation.\n\n"
        + prompt
    )

    raw_response = _call_openai(
        client,
        RESUME_SYSTEM_PROMPT,
        strict_prompt
    )

    result = _try_parse_json(raw_response)

    if result is not None:

        return _validate_resume_result(result)

    raise ValueError(
        "OpenAI returned an unparseable resume response "
        "after retry. Raw response: "
        + raw_response[:500]
    )


# =====================================================
# PARSE JOB DESCRIPTION
# =====================================================

def parse_job_description(raw_text: str) -> Dict:

    if not raw_text or not raw_text.strip():

        raise ValueError(
            "Job description text is empty."
        )

    client = _get_client()

    prompt = JD_USER_PROMPT.format(
        raw_text=raw_text
    )

    # First attempt

    raw_response = _call_openai(
        client,
        JD_SYSTEM_PROMPT,
        prompt
    )

    result = _try_parse_json(raw_response)

    if result is not None:

        logger.info(
            "Job description parsed successfully."
        )

        return _validate_jd_result(result)

    # Second attempt

    logger.warning(
        "OpenAI JD parsing returned invalid JSON. Retrying..."
    )

    strict_prompt = (
        "Return a valid JSON object matching the requested "
        "structure. Do not include any explanation.\n\n"
        + prompt
    )

    raw_response = _call_openai(
        client,
        JD_SYSTEM_PROMPT,
        strict_prompt
    )

    result = _try_parse_json(raw_response)

    if result is not None:

        return _validate_jd_result(result)

    raise ValueError(
        "OpenAI returned an unparseable job description "
        "response after retry. Raw response: "
        + raw_response[:500]
    )
