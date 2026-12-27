# College Knowledge Assistant (RAG starter)

Answers student questions **only from college documents**, with citations, version awareness
(newer circulars override old ones) and an honest "I could not find this" behaviour.

> The documents in `data/sample_docs/` are **fictional demo data**. Replace them with your real,
> permitted college documents before reporting any numbers.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q          # 7 tests
python -m src.evaluate       # retrieval experiments + threshold sweep
streamlit run app.py         # chat app
```

## How it works

1. `src/ingest.py` reads txt, md, pdf and docx, plus a metadata header (Title, Type, Date, Status, Regulation, Branch).
2. `src/chunking.py` splits by headings and sentences into overlapping chunks that keep title, section, page and date.
3. `src/retrievers.py` BM25 keyword search, TF-IDF (stand-in for semantic search), optional dense embeddings, and reciprocal-rank fusion.
4. `src/pipeline.py` filters superseded documents, retrieves, computes a confidence score and abstains below the threshold.
5. `src/generate.py` extractive baseline answer with citations, a prompt for a language model, and a citation/number check.
6. `src/evaluate.py` recall@k, MRR, top-1 fact check, abstention sweep.
7. `app.py` chat interface with sources, feedback buttons, an admin tab for uploads and unanswered questions.

## Metadata header (first lines of a .txt file)

```
Title: Fee Payment Circular 2026
Type: circular
Date: 2026-07-01
Status: active            # or superseded
Supersedes: Fee Payment Circular 2025
Regulation: all
Branch: all
```
For PDF and DOCX files without a header, the title comes from the file name and the status is active.
Add a sidecar or edit the loader if you want metadata for those too.

## Upgrades (in this order)

1. **Real documents.** Collect 8-10 official, permitted documents. Check how your PDFs extract (tables and scans are the usual problem).
2. **Your own test set.** Write 60-100 questions in `eval/questions.json` from your real documents (format: id, question, expected_doc, must_contain, type). Include unanswerable ones.
3. **Semantic search.** `pip install sentence-transformers`, set `EMBED_MODEL` to a multilingual embedding model of your choice (check its licence), and use mode `hybrid+dense`. Re-run the evaluation and compare.
4. **Answer model.** Set `LLM_MODEL` and choose provider `ollama` (local) or `anthropic` (hosted; key in the environment, never in code). Keep the rules in `src/generate.py` and keep the citation check.
5. **Reranker, query rewriting, Hindi and Telugu handling, role-based access, OCR, table extraction.**

## Honest limitations

- The sample corpus is tiny, so document-level recall is trivially high. Judge your system on your own larger set, and look at top-1 fact accuracy and abstention.
- TF-IDF is lexical; it does not understand Hindi or Telugu scripts or paraphrases. Hinglish works only when English keywords are present.
- The confidence threshold is a trade-off: higher means fewer wrong answers but more refusals. Tune it on your data.
- The extractive baseline copies sentences. It is for testing retrieval, not a finished answer generator.
- Never put personal data into the documents, the questions or the logs.
"# college-knowledge-assistant" 
