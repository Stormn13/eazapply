"""CLI helper: save generated files without overwriting earlier runs."""

from pathlib import Path


def write_unique(output_dir: Path, stem: str, files: dict[str, str | bytes]) -> dict[str, Path]:
    """Write files sharing one unused stem, e.g. {".tex": source, ".pdf": data}.

    Picks `stem`, then `stem-2`, `stem-3`, ... so no existing file stem is reused.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = {path.stem.casefold() for path in output_dir.iterdir() if path.is_file()}
    suffix = 1
    while True:
        candidate = stem if suffix == 1 else f"{stem}-{suffix}"
        if candidate.casefold() not in existing:
            break
        suffix += 1

    written: dict[str, Path] = {}
    for extension, content in files.items():
        path = output_dir / f"{candidate}{extension}"
        if isinstance(content, bytes):
            with path.open("xb") as handle:
                handle.write(content)
        else:
            with path.open("x", encoding="utf-8") as handle:
                handle.write(content)
        written[extension] = path
    return written
