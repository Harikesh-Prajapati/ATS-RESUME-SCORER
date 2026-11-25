import logging
from typing import Dict, List, Optional, Any

import spacy
from sentence_transformers import SentenceTransformer

# OpenAI parser import
from backend.services.Open_AI_parser import (
    parse_resume,
    parse_job_description,
)

from backend.services.jd_matcher import compare_resume_with_jd
from backend.services.feedback_engine import (
    analyze_issues,
    generate_issues_summary,
)
from backend.services.ats_scorer import (
    calculate_overall_score,
    validate_skills_with_projects,
)
from backend.utils.file_utils import (
    get_default_grammar_results,
    get_default_location_results,
)


logger = logging.getLogger("ats_resume_scorer")


def _safe_list(value: Any) -> List:
    """Return a list only when the supplied value is a list."""
    return value if isinstance(value, list) else []


def _safe_int(value: Any, default: int = 0) -> int:
    """Convert a value to an integer without raising an exception."""
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return default


def _unique_list(items: List) -> List:
    """Remove duplicate items while preserving their original order."""
    result = []
    seen = set()

    for item in items:
        if not isinstance(item, str):
            continue

        item = item.strip()

        if item and item.lower() not in seen:
            seen.add(item.lower())
            result.append(item)

    return result


def analyze_full_resume(
    resume_text: str,
    nlp: spacy.Language,
    embedder: SentenceTransformer,
    job_description: Optional[str] = None,
) -> Dict:
    """
    Perform complete resume analysis.

    Steps:
    1. Parse resume using OpenAI.
    2. Extract skills, projects, experience and keywords.
    3. Validate skills using project and experience evidence.
    4. Compare resume with the job description, if provided.
    5. Calculate ATS scores.
    6. Generate feedback and strengths.
    """

    # --------------------------------------------------
    # 1. Validate input
    # --------------------------------------------------

    if not isinstance(resume_text, str) or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    resume_text = resume_text.strip()

    logger.info("Starting full resume analysis.")

    # --------------------------------------------------
    # 2. Parse resume using OpenAI
    # --------------------------------------------------

    parsed_resume = parse_resume(resume_text)

    if not isinstance(parsed_resume, dict):
        raise ValueError(
            "Resume parsing failed. The OpenAI parser did not return valid data."
        )

    logger.info(
        "OpenAI parsed summary: %r",
        str(parsed_resume.get("professional_summary") or "")[:100],
    )

    skills = _safe_list(parsed_resume.get("skills"))
    projects = _safe_list(parsed_resume.get("projects"))
    keywords = _safe_list(parsed_resume.get("keywords"))
    action_verbs = _safe_list(parsed_resume.get("action_verbs"))
    experience = _safe_list(parsed_resume.get("experience"))

    logger.info("Parsed skills count: %d", len(skills))
    logger.info("Parsed experience count: %d", len(experience))
    logger.info("Parsed projects count: %d", len(projects))

    # --------------------------------------------------
    # 3. Calculate total experience
    # --------------------------------------------------

    experience_months = sum(
        _safe_int(entry.get("duration_months"))
        for entry in experience
        if isinstance(entry, dict)
    )

    # --------------------------------------------------
    # 4. Extract contact information
    # --------------------------------------------------

    contact_info = {
        "email": parsed_resume.get("email"),
        "phone": parsed_resume.get("phone"),
        "linkedin": parsed_resume.get("linkedin"),
        "github": parsed_resume.get("github"),
        "portfolio": parsed_resume.get("portfolio"),
    }

    # --------------------------------------------------
    # 5. Validate skills using projects and experience
    # --------------------------------------------------

    skill_validation = validate_skills_with_projects(
        skills=skills,
        projects=projects,
        experience_entries=experience,
        embedder=embedder,
    )

    if not isinstance(skill_validation, dict):
        skill_validation = {}

    # --------------------------------------------------
    # 6. Compare resume with job description
    # --------------------------------------------------

    jd_comparison_result = None
    jd_keywords = None

    if job_description and job_description.strip():

        job_description = job_description.strip()

        parsed_jd = parse_job_description(job_description)

        if not isinstance(parsed_jd, dict):
            raise ValueError(
                "Job description parsing failed. "
                "The OpenAI parser did not return valid data."
            )

        jd_keywords = _unique_list(
            _safe_list(parsed_jd.get("keywords"))
            + _safe_list(parsed_jd.get("required_skills"))
            + _safe_list(parsed_jd.get("preferred_skills"))
        )

        jd_comparison_result = compare_resume_with_jd(
            resume_text=resume_text,
            resume_keywords=keywords,
            resume_skills=skills,
            jd_text=job_description,
            jd_keywords=jd_keywords,
            embedder=embedder,
            nlp=nlp,
        )

        if not isinstance(jd_comparison_result, dict):
            jd_comparison_result = {}

    # --------------------------------------------------
    # 7. Get default grammar and location results
    # --------------------------------------------------

    grammar_results = get_default_grammar_results()
    location_results = get_default_location_results()

    # --------------------------------------------------
    # 8. Calculate overall ATS score
    # --------------------------------------------------

    scores = calculate_overall_score(
        text=resume_text,
        parsed_resume=parsed_resume,
        skills=skills,
        keywords=keywords,
        action_verbs=action_verbs,
        skill_validation_results=skill_validation,
        grammar_results=grammar_results,
        location_results=location_results,
        jd_keywords=jd_keywords,
        experience_months=experience_months,
    )

    if not isinstance(scores, dict):
        raise ValueError("ATS score calculation did not return valid results.")

    # --------------------------------------------------
    # 9. Generate detailed feedback
    # --------------------------------------------------

    detailed_feedback = analyze_issues(
        resume_text=resume_text,
        parsed_resume=parsed_resume,
        skills=skills,
        projects=projects,
        action_verbs=action_verbs,
        skill_validation=skill_validation,
        scores=scores,
        contact_info=contact_info,
    )

    if detailed_feedback is None:
        detailed_feedback = []

    issues_summary = generate_issues_summary(detailed_feedback)

    # --------------------------------------------------
    # 10. Prepare skill validation details
    # --------------------------------------------------

    validated_raw = _safe_list(
        skill_validation.get("validated_skills")
    )

    unvalidated_raw = _safe_list(
        skill_validation.get("unvalidated_skills")
    )

    validated_details = []

    for item in validated_raw:
        if not isinstance(item, dict):
            continue

        validated_details.append({
            "skill": item.get("skill", ""),
            "projects": _safe_list(item.get("projects")),
        })

    total_skills = len(validated_raw) + len(unvalidated_raw)

    validation_pct = round(
        (len(validated_raw) / total_skills * 100)
        if total_skills > 0
        else 0,
        1,
    )

    skill_validation_details = {
        "validated": validated_details,
        "unvalidated": unvalidated_raw,
        "total": total_skills,
        "validated_count": len(validated_details),
        "validation_pct": validation_pct,
    }

    # --------------------------------------------------
    # 11. Prepare matched and missing keywords
    # --------------------------------------------------

    if jd_comparison_result:
        matched_keywords = _safe_list(
            jd_comparison_result.get("matched_keywords")
        )

        missing_keywords = _safe_list(
            jd_comparison_result.get("missing_keywords")
        )
    else:
        matched_keywords = keywords[:20]
        missing_keywords = []

    # --------------------------------------------------
    # 12. Generate resume strengths
    # --------------------------------------------------

    strengths = _generate_strengths(
        parsed_resume=parsed_resume,
        skills=skills,
        projects=projects,
        action_verbs=action_verbs,
        skill_validation=skill_validation,
        scores=scores,
    )

    # --------------------------------------------------
    # 13. Final response
    # --------------------------------------------------

    result = {
        "ATS_score": scores.get("overall_score", 0),
        "ats_score": scores.get("overall_score", 0),

        "component_scores": {
            "formatting": scores.get("formatting_score", 0),
            "keywords": scores.get("keywords_score", 0),
            "content": scores.get("content_score", 0),
            "skill_validation": scores.get("skill_validation_score", 0),
            "ats_compatibility": scores.get("ats_compatibility_score", 0),
        },

        "issues_summary": issues_summary,
        "detailed_feedback": detailed_feedback,

        "jd_match_analysis": jd_comparison_result,
        "jd_comparison": jd_comparison_result,

        "skills": skills,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,

        "strengths": strengths,

        "interpretation": scores.get(
            "overall_interpretation", ""
        ),

        "skill_validation_details": skill_validation_details,
        "experience_months": experience_months,
    }

    logger.info(
        "Resume analysis completed successfully. ATS score: %s",
        result["ats_score"],
    )

    return result


def _generate_strengths(
    parsed_resume: Dict,
    skills: List,
    projects: List,
    action_verbs: List,
    skill_validation: Dict,
    scores: Dict,
) -> List[str]:
    """
    Generate strengths based on the actual resume data.
    """

    strengths = []

    # --------------------------------------------------
    # Resume sections
    # --------------------------------------------------

    if _safe_list(parsed_resume.get("experience")):
        strengths.append(
            "Has a dedicated Experience section"
        )

    if projects:
        strengths.append(
            "Includes a Projects section showcasing applied skills"
        )

    if _safe_list(parsed_resume.get("education")):
        strengths.append(
            "Education section is present"
        )

    if skills:
        strengths.append(
            "Clear Skills section with listed technologies"
        )

    professional_summary = parsed_resume.get(
        "professional_summary"
    )

    if isinstance(professional_summary, str) and professional_summary.strip():
        strengths.append(
            "Professional Summary provides a quick overview"
        )

    # --------------------------------------------------
    # Skills and action verbs
    # --------------------------------------------------

    if len(skills) >= 8:
        strengths.append(
            f"Strong skill set: {len(skills)} skills detected"
        )

    if len(action_verbs) >= 5:
        strengths.append(
            f"Uses {len(action_verbs)} strong action verbs in bullet points"
        )

    # --------------------------------------------------
    # Skill validation
    # --------------------------------------------------

    validated = _safe_list(
        skill_validation.get("validated_skills")
    )

    if len(validated) >= 3:
        strengths.append(
            f"{len(validated)} skills are backed by project/experience evidence"
        )

    # --------------------------------------------------
    # ATS component scores
    # --------------------------------------------------

    if _safe_int(scores.get("formatting_score")) >= 16:
        strengths.append(
            "Well-formatted and ATS-friendly structure"
        )

    if _safe_int(scores.get("content_score")) >= 20:
        strengths.append(
            "Content quality is high with measurable achievements"
        )

    return strengths