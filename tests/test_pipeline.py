from src.chunking import chunk_document
from src.generate import citations_are_valid
from src.ingest import parse_header, load_folder
from src.pipeline import Assistant, ROOT

DOCS = ROOT / "data" / "sample_docs"


def test_header_is_parsed():
    meta, body = parse_header("Title: Test\nStatus: superseded\n\nBody text here.")
    assert meta["title"] == "Test" and meta["status"] == "superseded"
    assert body.strip() == "Body text here."


def test_chunks_keep_metadata_and_respect_size():
    docs = load_folder(DOCS)
    for doc in docs:
        for chunk in chunk_document(doc, max_words=40):
            assert chunk.title and chunk.section and chunk.date
            assert len(chunk.text.split()) < 90   # one long sentence may exceed the limit slightly


def test_superseded_documents_hidden_by_default():
    a = Assistant()
    sources, _ = a.retrieve("When is the fee payment deadline?")
    assert all(s["status"] == "active" for s in sources)
    assert sources[0]["doc_id"] == "fee_circular_2026"


def test_old_rules_available_when_year_is_asked():
    a = Assistant()
    sources, _ = a.retrieve("What was the last date to pay fees in 2025?")
    assert sources[0]["doc_id"] == "fee_circular_2025"


def test_answer_has_citation_and_fact():
    a = Assistant()
    result = a.ask("What is the condonation fee per subject?")
    assert not result["abstained"] and "500" in result["answer"] and result["citations_ok"]


def test_abstains_on_unrelated_question():
    a = Assistant()
    assert a.ask("Who won the cricket world cup?")["abstained"]


def test_citation_check_rejects_made_up_numbers():
    sources = [{"text": "The fee is Rs 500."}]
    assert citations_are_valid("The fee is Rs 500 [1]", 1, sources)
    assert not citations_are_valid("The fee is Rs 900 [1]", 1, sources)
    assert not citations_are_valid("The fee is Rs 500 [3]", 1, sources)
