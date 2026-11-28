import json
from datetime import date
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig

from core.models import get_model
from core.states import ResumeState


def _parse_ats_result(content: Any) -> tuple[float, list[str]]:
    if not isinstance(content, str):
        raise ValueError("ATS evaluator must return a JSON string.")

    text = content.strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("ATS evaluator returned invalid JSON.") from exc

    if not isinstance(result, dict):
        raise ValueError("ATS evaluator response must be a JSON object.")

    score = result.get("score")
    feedback = result.get("feedback")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 10:
        raise ValueError("ATS evaluator score must be a number between 0 and 10.")
    if not isinstance(feedback, list) or not all(
        isinstance(item, str) and item.strip() for item in feedback
    ):
        raise ValueError("ATS evaluator feedback must be a list of non-empty strings.")

    return float(score), feedback


def ats_score(state: ResumeState, config: RunnableConfig | None = None) -> dict[str, object]:
    resume = state.get("resume_text")
    job_description = state.get("jd")
    if not resume or not job_description:
        raise ValueError("ATS scoring requires both resume_text and jd.")

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Evaluate this resume against the job description as an ATS-focused reviewer. "
            "Score from 0 to 10 based on evidence-backed alignment of required skills, relevant "
            "experience/projects, keyword coverage, and clarity/readability. Do not reward "
            "fabricated or unsupported claims. Give concise, actionable improvements grounded "
            "only in facts already present in the resume. Return only valid JSON with exactly "
            'these keys: {{"score": number, "feedback": ["actionable improvement"]}}. '
            "Use an empty feedback array when there is no meaningful improvement to suggest. "
            "Today's date is {today}. Dates on or before today are in the past: never treat them "
            "as future, suspicious, or a reason to lower the score."
        ),
        (
            "human",
            "Job description:\n{job_description}\n\nResume to evaluate:\n{resume}",
        ),
    ])
    response = (prompt | get_model(config)).invoke({
        "job_description": job_description,
        "resume": resume,
        "today": date.today().isoformat(),
    })
    score, feedback = _parse_ats_result(response.content)

    history = [*state.get("ats_score_history", []), score]
    best_score = state.get("best_ats_score", -1.0)
    best_resume = state.get("best_resume_text", "")
    if score > best_score:
        best_score = score
        best_resume = resume

    return {
        "ats_score": score,
        "ats_feedback": feedback,
        "ats_score_history": history,
        "best_ats_score": best_score,
        "best_resume_text": best_resume,
    }


ATS_TARGET_SCORE = 9.5
ATS_MIN_IMPROVEMENT = 0.1
ATS_MAX_ITERATIONS = 5


def stop_reason(history: list[float], iteration: int) -> str | None:
    """Why the revision loop should stop now, or None to keep revising."""
    if not history:
        raise ValueError("ATS routing requires a score history.")

    current_score = history[-1]
    if current_score >= ATS_TARGET_SCORE:
        return f"reached the target score ({ATS_TARGET_SCORE:g})"
    if len(history) > 1:
        previous = history[-2]
        if current_score < previous:
            return f"score dropped ({previous:.1f} → {current_score:.1f}); keeping the best draft"
        if current_score - previous < ATS_MIN_IMPROVEMENT:
            return f"score didn't improve ({previous:.1f} → {current_score:.1f})"
    if iteration >= ATS_MAX_ITERATIONS:
        return f"reached the {ATS_MAX_ITERATIONS}-draft limit"
    return None


def route_after_ats_score(state: ResumeState) -> str:
    history = state.get("ats_score_history", [])
    reason = stop_reason(history, state.get("resume_iteration", 0))
    return "revise_resume" if reason is None else "generate_latex"
