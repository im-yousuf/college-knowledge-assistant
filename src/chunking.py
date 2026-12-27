"""Split documents into overlapping, citation-ready chunks."""
import re
from dataclasses import dataclass

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    page: int
    date: str
    status: str
    regulation: str
    branch: str
    text: str          # shown to the user as the evidence
    index_text: str    # used for search (title and section help retrieval)


def _sections(page_text: str):
    """Yield (section_title, paragraph_text) using lines that start with '## '."""
    section, buffer = "General", []
    for line in page_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("NOTE:"):
            continue
        if stripped.startswith("## "):
            if buffer:
                yield section, " ".join(buffer)
                buffer = []
            section = stripped[3:].strip()
        elif stripped:
            buffer.append(stripped)
    if buffer:
        yield section, " ".join(buffer)


def chunk_document(doc, max_words: int = 120, overlap_sentences: int = 1):
    chunks, counter = [], 0
    for page_no, page_text in doc.pages:
        for section, text in _sections(page_text):
            sentences = [s for s in SENTENCE_SPLIT.split(text) if s]
            current, words = [], 0
            for sentence in sentences:
                n = len(sentence.split())
                if current and words + n > max_words:
                    chunks.append(_make(doc, page_no, section, current, counter))
                    counter += 1
                    current = current[-overlap_sentences:] if overlap_sentences else []
                    words = sum(len(s.split()) for s in current)
                current.append(sentence)
                words += n
            if current:
                chunks.append(_make(doc, page_no, section, current, counter))
                counter += 1
    return chunks


def _make(doc, page_no, section, sentences, counter):
    text = " ".join(sentences)
    return Chunk(
        chunk_id=f"{doc.doc_id}#{counter}",
        doc_id=doc.doc_id, title=doc.title, section=section, page=page_no,
        date=doc.date, status=doc.status, regulation=doc.regulation, branch=doc.branch,
        text=text, index_text=f"{doc.title}. {section}. {text}",
    )


def chunk_all(docs, max_words: int = 120, overlap_sentences: int = 1):
    out = []
    for doc in docs:
        out.extend(chunk_document(doc, max_words, overlap_sentences))
    return out
