import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig

from core.compiler import CompileResult, compile_latex, log_tail
from core.models import get_model
from core.states import ResumeState


MAX_REPAIR_ATTEMPTS = 2


class LatexCompileError(RuntimeError):
    """Compilation failed for good; carries the last source and log so callers can keep them."""

    def __init__(self, message: str, source: str, log: str):
        super().__init__(message)
        self.source = source
        self.log = log


def _has_balanced_braces(source: str) -> bool:
    depth = 0
    escaped = False
    in_comment = False

    for character in source:
        if character == "\n":
            in_comment = False
            escaped = False
            continue
        if in_comment:
            continue
        if character == "%" and not escaped:
            in_comment = True
            continue
        if character == "{" and not escaped:
            depth += 1
        elif character == "}" and not escaped:
            depth -= 1
            if depth < 0:
                return False
        if character == "\\":
            escaped = not escaped
        else:
            escaped = False

    return depth == 0


def _clean_repaired_latex(response: str) -> str:
    source = response.strip()
    if source.startswith("```"):
        source = re.sub(r"^```(?:latex|tex)?\s*", "", source, flags=re.IGNORECASE)
        source = re.sub(r"\s*```$", "", source)
    if not source:
        raise ValueError("The LaTeX repair model returned an empty document.")
    if source.count(r"\begin{document}") != 1 or source.count(r"\end{document}") != 1:
        raise ValueError("The LaTeX repair model did not return one complete document.")
    if not _has_balanced_braces(source):
        raise ValueError("The LaTeX repair model returned unbalanced braces.")
    return source


def repair_latex(source: str, diagnostics: str, model) -> str:
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Repair LaTeX compilation errors in the supplied complete resume source. Return the "
            "entire corrected LaTeX document only, not a code fence or explanation. Make the "
            "smallest syntax changes needed to compile. Preserve all resume facts, formatting, "
            "and template commands; do not invent, delete, or rewrite resume content."
        ),
        (
            "human",
            "Compiler diagnostics:\n{diagnostics}\n\nComplete LaTeX source:\n{source}",
        ),
    ])
    response = (prompt | model | StrOutputParser()).invoke({
        "diagnostics": diagnostics,
        "source": source,
    })
    return _clean_repaired_latex(response)


def diagnostics_for(result: CompileResult) -> str:
    return log_tail(result.log)


def latex_to_pdf(state: ResumeState, config: RunnableConfig | None = None) -> dict[str, object]:
    """Compile, asking the model to repair the source up to MAX_REPAIR_ATTEMPTS times."""
    source = state.get("latex")
    if not source:
        raise ValueError("PDF conversion requires latex.")

    for repair_attempt in range(MAX_REPAIR_ATTEMPTS + 1):
        result = compile_latex(source)
        if result.pdf is not None:
            return {"latex": source, "pdf": result.pdf}

        diagnostics = diagnostics_for(result)
        if repair_attempt == MAX_REPAIR_ATTEMPTS:
            raise LatexCompileError(
                f"LaTeX compilation failed after {MAX_REPAIR_ATTEMPTS} repair attempts.\n{diagnostics}",
                source,
                result.log,
            )
        try:
            source = repair_latex(source, diagnostics, get_model(config))
        except ValueError as exc:
            if repair_attempt + 1 == MAX_REPAIR_ATTEMPTS:
                raise LatexCompileError(
                    f"LaTeX compilation failed after {repair_attempt + 1} repair attempts.\n"
                    f"{diagnostics}\nLaTeX repair response was rejected: {exc}",
                    source,
                    result.log,
                ) from exc
        except Exception as exc:
            raise LatexCompileError(f"LaTeX repair failed: {exc}", source, result.log) from exc

    raise RuntimeError("LaTeX compilation ended without producing a PDF.")
