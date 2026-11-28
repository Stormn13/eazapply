from datetime import date

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig

from core.models import get_model
from core.states import ResumeState


def jd_to_resume(state: ResumeState, config: RunnableConfig | None = None):
    source_text = state.get("source_text", "").strip()
    if not source_text:
        raise ValueError("Drafting requires source_text extracted from the source resumes.")
    current_resume = state.get("resume_text", "")
    feedback = state.get("ats_feedback", [])

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Rewrite a resume using only facts explicitly stated in the provided source resumes. "
            "Do not invent or infer the candidate's name, contact details, education, dates, GPA, "
            "employers, job titles, projects, technologies, achievements, or metrics. Omit details "
            "that are not supported by the source resumes; never use placeholders. Tailor the "
            "selection and wording to the job description, but do not claim a skill or experience "
            "unless a source resume supports it. When revising a draft, preserve accurate facts "
            "and apply only feedback supported by the source resumes. Return only the finished "
            "resume. Do not include "
            "an introduction, analysis, match table, assumptions, or follow-up advice. "
            "Today's date is {today}. Dates on or before today are in the past: never treat them "
            "as future, suspicious, or something to hide or reword."
        ),
        (
            "human",
            "Job description:\n{job_description}\n\n"
            "Source resumes:\n{source_resumes}\n\n"
            "Current draft (empty on first pass):\n{current_resume}\n\n"
            "ATS feedback to address when supported by the source resumes:\n{ats_feedback}\n\n"
            "Produce one concise, job-tailored resume based on these source resumes."
        ),
    ])

    chain = (
        prompt
        | get_model(config)
        | StrOutputParser()
    )

    response = chain.invoke({
        "source_resumes": source_text,
        "today": date.today().isoformat(),
        "job_description": state["jd"],  # type: ignore
        "current_resume": current_resume,
        "ats_feedback": "\n".join(f"- {item}" for item in feedback) or "None; create the first draft.",
    })

    return {
        "resume_text": response,
        "resume_iteration": state.get("resume_iteration", 0) + 1,
    }
