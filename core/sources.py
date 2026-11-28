"""Turn source resume PDFs into the text block the drafting prompt uses."""

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class SourceError(ValueError):
    """A source PDF could not be read."""


def extract_pdf_text(data: bytes, name: str) -> str:
    if not data.startswith(b"%PDF"):
        raise SourceError(f"{name} is not a PDF file.")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise SourceError(f"{name} is password-protected.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except (PdfReadError, ValueError, KeyError) as exc:
        if isinstance(exc, SourceError):
            raise
        raise SourceError(f"{name} could not be read as a PDF.") from exc
    return "\n\n".join(page for page in pages if page)


def format_sources(sources: list[tuple[str, str]]) -> str:
    """Label each source so the model can tell resumes apart."""
    return "\n\n".join(
        f"[Source resume: {name}]\n{text}" for name, text in sources if text.strip()
    )


def load_source_dir(data_path: Path) -> str:
    """CLI helper: read every PDF under data_path except previously generated output."""
    generated_path = data_path / "generated"
    sources = [
        (path.name, extract_pdf_text(path.read_bytes(), path.name))
        for path in sorted(data_path.rglob("*.pdf"))
        if not path.is_relative_to(generated_path)
    ]
    text = format_sources(sources)
    if not text:
        raise FileNotFoundError(f"No readable resume PDFs found under {data_path}")
    return text
