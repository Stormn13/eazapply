from typing import NotRequired, TypedDict


class ResumeState(TypedDict):
    jd_link: str
    source_text: NotRequired[str]
    error_code: NotRequired[int]
    error_message: NotRequired[str]
    raw_website_text: NotRequired[str]
    jd: NotRequired[str]
    resume_text: NotRequired[str]
    resume_iteration: NotRequired[int]
    ats_score: NotRequired[float]
    ats_feedback: NotRequired[list[str]]
    ats_score_history: NotRequired[list[float]]
    best_resume_text: NotRequired[str]
    best_ats_score: NotRequired[float]
    latex: NotRequired[str]
    filename_stem: NotRequired[str]
    pdf: NotRequired[bytes]
