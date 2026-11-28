from langchain_core.runnables import RunnableConfig

from core.models import get_model
from core.states import ResumeState


def jd_extraction(state: ResumeState, config: RunnableConfig | None = None):
    raw_text = state["raw_website_text"]  # type: ignore
    prompt = f"take this text of the full website - {raw_text} and explain the job description in consise manner and in bullet points"
    output = get_model(config).invoke(prompt).content
    return {"jd": output}
