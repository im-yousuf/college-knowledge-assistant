"""Load documents (txt, md, pdf, docx) and read their metadata header."""
from dataclasses import dataclass, field
from pathlib import Path

HEADER_KEYS = {"title", "type", "date", "status", "supersedes", "regulation", "branch"}


@dataclass
class Document:
    doc_id: str
    title: str
    doc_type: str = "document"
    date: str = ""
    status: str = "active"
    supersedes: str = ""
    regulation: str = "all"
    branch: str = "all"
    pages: list = field(default_factory=list)  # list of (page_number, text)


def parse_header(text: str):
    """Read 'Key: value' lines at the top of a file until the first blank line."""
    meta, lines = {}, text.splitlines()
    i = 0
    while i < len(lines) and lines[i].strip():
        line = lines[i]
        if ":" in line:
            key, value = line.split(":", 1)
            key = key.strip().lower()
            if key in HEADER_KEYS:
                meta[key] = value.split("#")[0].strip()
        i += 1
    body = "\n".join(lines[i:]) if meta else text
    return meta, body


def _read_pdf(path: Path):
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    return [(n + 1, page.extract_text() or "") for n, page in enumerate(reader.pages)]


def _read_docx(path: Path):
    import docx
    document = docx.Document(str(path))
    return [(1, "\n".join(p.text for p in document.paragraphs))]


def load_file(path: Path) -> Document:
    suffix = path.suffix.lower()
    meta = {}
    if suffix in {".txt", ".md"}:
        meta, body = parse_header(path.read_text(encoding="utf-8"))
        pages = [(1, body)]
    elif suffix == ".pdf":
        pages = _read_pdf(path)
    elif suffix == ".docx":
        pages = _read_docx(path)
    else:
        raise ValueError(f"Unsupported file type: {path.name}")
    return Document(
        doc_id=path.stem,
        title=meta.get("title", path.stem.replace("_", " ").title()),
        doc_type=meta.get("type", "document"),
        date=meta.get("date", ""),
        status=meta.get("status", "active").lower(),
        supersedes=meta.get("supersedes", ""),
        regulation=meta.get("regulation", "all"),
        branch=meta.get("branch", "all"),
        pages=pages,
    )


def load_folder(*folders) -> list:
    docs = []
    for folder in folders:
        folder = Path(folder)
        if not folder.exists():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in {".txt", ".md", ".pdf", ".docx"}:
                docs.append(load_file(path))
    return docs
