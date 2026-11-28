"""Command-line runner: python main.py <job-posting-url>"""

import sys
from pathlib import Path

from langgraph.graph import END, START, StateGraph

import core.nodes.ats_score as ats_score
import core.nodes.jd_extraction as jd_extraction
import core.nodes.jd_to_resume as jd_to_resume
import core.nodes.latex_to_pdf as latex_to_pdf
import core.nodes.resume_to_latex as resume_to_latex
import core.nodes.webscrap as webscrap
from core.output import write_unique
from core.sources import load_source_dir
from core.states import ResumeState

ROOT_PATH = Path(__file__).resolve().parent
USER_DATA_PATH = ROOT_PATH / "user_data"
OUTPUT_PATH = USER_DATA_PATH / "generated"

graph = StateGraph(ResumeState)
graph.add_node("webscrap", webscrap.webscrap)
graph.add_node("jd_extraction", jd_extraction.jd_extraction)
graph.add_node("jd_to_resume", jd_to_resume.jd_to_resume)
graph.add_node("ats_score", ats_score.ats_score)
graph.add_node("resume_to_latex", resume_to_latex.resume_to_latex)
graph.add_node("latex_to_pdf", latex_to_pdf.latex_to_pdf)
graph.add_edge(START, "webscrap")
graph.add_conditional_edges(
    "webscrap",
    webscrap.route_after_webscrap,
    {"extract": "jd_extraction", "stop": END},
)
graph.add_edge("jd_extraction", "jd_to_resume")
graph.add_edge("jd_to_resume", "ats_score")
graph.add_conditional_edges(
    "ats_score",
    ats_score.route_after_ats_score,
    {
        "revise_resume": "jd_to_resume",
        "generate_latex": "resume_to_latex",
    },
)
graph.add_edge("resume_to_latex", "latex_to_pdf")
graph.add_edge("latex_to_pdf", END)
workflow = graph.compile()


def run(jd_link: str) -> int:
    initial_state: ResumeState = {
        "jd_link": jd_link,
        "source_text": load_source_dir(USER_DATA_PATH),
    }
    try:
        final_state = workflow.invoke(initial_state)
    except latex_to_pdf.LatexCompileError as exc:
        written = write_unique(OUTPUT_PATH, "failed-resume", {".tex": exc.source, ".log": exc.log})
        print(f"{exc}\nThe failed source and compiler log were kept at {written['.tex']}", file=sys.stderr)
        return 1

    if final_state.get("error_code"):
        print(final_state.get("error_message", "The job page could not be read."), file=sys.stderr)
        return 1

    written = write_unique(
        OUTPUT_PATH,
        final_state["filename_stem"],
        {".tex": final_state["latex"], ".pdf": final_state["pdf"]},
    )
    print(f"Resume PDF created: {written['.pdf']}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python main.py <job-posting-url>", file=sys.stderr)
        sys.exit(2)
    sys.exit(run(sys.argv[1]))
