"""LaTeX -> PDF compilation.

Two backends:
- remote: a latex-on-http service (default https://latex.ytotech.com), configurable
  with LATEX_COMPILE_URL. The web API always uses this one.
- local: pdflatex on PATH. CLI only. Never compile untrusted LaTeX locally: TeX can
  read any file the process can (including environment secrets).
"""

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import requests

DEFAULT_COMPILE_URL = "https://latex.ytotech.com/builds/sync"
REMOTE_TIMEOUT_SECONDS = 60
LOCAL_TIMEOUT_SECONDS = 120


class CompilerUnavailable(RuntimeError):
    """The compiler could not be reached or failed for reasons unrelated to the LaTeX."""


@dataclass
class CompileResult:
    pdf: bytes | None
    log: str


def compile_remote(source: str, url: str | None = None) -> CompileResult:
    url = url or os.environ.get("LATEX_COMPILE_URL", "").strip() or DEFAULT_COMPILE_URL
    try:
        response = requests.post(
            url,
            json={"compiler": "pdflatex", "resources": [{"main": True, "content": source}]},
            timeout=REMOTE_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise CompilerUnavailable(f"The PDF service could not be reached: {exc}") from exc

    content_type = response.headers.get("content-type", "")
    if response.status_code in (200, 201) and content_type.startswith("application/pdf"):
        return CompileResult(pdf=response.content, log="")

    if response.status_code == 400:
        try:
            data = response.json()
        except ValueError:
            data = {}
        if data.get("error") == "COMPILATION_ERROR":
            log_files = data.get("log_files") or {}
            log = "\n".join(str(text) for text in log_files.values()) or str(data.get("logs", ""))
            return CompileResult(pdf=None, log=log)
        raise CompilerUnavailable(f"The PDF service rejected the request: {data.get('error', response.text[:200])}")

    raise CompilerUnavailable(f"The PDF service returned HTTP {response.status_code}.")


def compile_local(source: str) -> CompileResult:
    compiler = shutil.which("pdflatex")
    if compiler is None:
        raise CompilerUnavailable(
            "pdflatex is required for local compilation. Install MiKTeX or TeX Live, "
            "or set LATEX_COMPILER=remote."
        )
    with tempfile.TemporaryDirectory(prefix="resume-latex-") as work:
        work_path = Path(work)
        tex = work_path / "resume.tex"
        tex.write_text(source, encoding="utf-8")
        try:
            result = subprocess.run(
                [
                    compiler,
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "-file-line-error",
                    "-output-directory",
                    str(work_path),
                    str(tex),
                ],
                cwd=work_path,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=LOCAL_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise CompilerUnavailable(
                f"LaTeX compilation timed out after {LOCAL_TIMEOUT_SECONDS} seconds."
            ) from exc

        pdf_path = tex.with_suffix(".pdf")
        log_path = tex.with_suffix(".log")
        log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        if result.returncode == 0 and pdf_path.is_file():
            return CompileResult(pdf=pdf_path.read_bytes(), log=log)
        output = "\n".join(
            part for part in (f"pdflatex exited with status {result.returncode}.", result.stdout, result.stderr) if part
        )
        return CompileResult(pdf=None, log=f"{output}\n{log}".strip())


def compile_latex(source: str, backend: str | None = None) -> CompileResult:
    """backend: "remote", "local", or "auto" (local pdflatex if installed, else remote)."""
    backend = (backend or os.environ.get("LATEX_COMPILER", "auto")).strip().lower()
    if backend == "remote":
        return compile_remote(source)
    if backend == "local":
        return compile_local(source)
    if backend == "auto":
        return compile_local(source) if shutil.which("pdflatex") else compile_remote(source)
    raise ValueError(f"Unknown LATEX_COMPILER value: {backend!r}")


def log_tail(log: str, lines: int = 80) -> str:
    return "\n".join(log.splitlines()[-lines:])
