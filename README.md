# ICMR Standard Treatment Workflows - Knowledge-Graph Clinical Q&A

A Graph-RAG pipeline that answers clinical questions from **188 official ICMR Standard Treatment Workflows (STWs)**. It selects the right guideline for a question, retrieves the relevant statements from a **15,590-node knowledge graph**, and returns a cited answer (guideline, section, page, link to the official PDF).

> Reference/demo tool built from public ICMR documents. Not medical advice and not a clinical decision-support system.

![Web UI: cited answer, matched guidelines and source excerpts](docs/demo.png)

## Results
| | |
|---|---|
| Source documents | 200 PDFs scraped from icmr.gov.in -> 188 clinical workflows used |
| Graph size | **15,590 nodes / 54,881 edges** (Neo4j-loadable) |
| Retrieval accuracy | **98% top-1, 100% top-3** on a 60-question self-written test set (`data/eval_result.txt`) |
| Answer latency | ~1-8 s with Gemini; instant extractive fallback |

Note: the test set was written by the author, so treat it as a sanity check, not an independent benchmark.

## Architecture
```mermaid
flowchart LR
  A[ICMR website] -->|scrape + download| B[188 STW PDFs]
  B -->|PyMuPDF| C[Text by page]
  C -->|statement splitting + entity extraction| D[(Knowledge graph<br/>NetworkX / Neo4j)]
  Q[Question] --> E[Synonym expansion + entity linking]
  E --> F[Guideline ranking<br/>TF-IDF + graph evidence]
  D --> F
  F --> G[Statement retrieval<br/>intent-aware, in top guidelines]
  G --> H[Gemini answer from excerpts only<br/>or extractive fallback]
  H --> I[Cited answer + source excerpts]
```

### Graph schema
**Nodes:** Guideline, Condition, Specialty, ICD10, Section, Statement (9.3k), Drug, Dose, Investigation, Symptom, Threshold, ReferralLevel, Route, Duration, Frequency, Term, Reference.
**Edges:** `ABOUT, HAS_SECTION, HAS_STATEMENT, FROM_GUIDELINE, NEXT, TREATED_WITH, DIAGNOSED_BY, PRESENTS_WITH, DOSED_AS, REFER_TO, MENTIONS_*, CITES, IN_SPECIALTY, HAS_ICD10`.

## Run it
```bash
pip install -r requirements.txt
python src/download_pdfs.py          # fetch PDFs listed in data/urls.txt (~430 MB)
python src/extract.py                # PDFs -> data/text.json
python src/build_graph.py            # -> data/kg.pkl, nodes.csv, edges.csv
python src/evaluate.py               # retrieval accuracy
python src/app.py                    # web UI at http://localhost:5000
python src/qa.py "Dose of salbutamol in severe acute asthma?"   # CLI
```
Optional LLM answers: create `.env` with `GEMINI_API_KEY=...` (model: `GEMINI_MODEL`, default `gemini-3.1-flash-lite`). Without a key the app returns quoted guideline text with page citations.
Optional Neo4j: `python src/load_neo4j.py bolt://localhost:7687 neo4j <password>`.

## Design decisions
- **Graph + text retrieval, not text alone:** drug/symptom/test links in the graph boost guidelines whose conditions involve them.
- **Specific over bundled:** combined specialty PDFs are down-weighted and de-duplicated so individual workflows win.
- **Grounded generation:** the LLM only sees retrieved excerpts, must cite them, and must say when they are insufficient (it declines to invent doses).
- **Pure-Python TF-IDF:** no heavy ML dependencies; runs anywhere.

## Limitations
- STWs are flowcharts, so some extracted statements are merged fragments.
- Entity extraction uses curated keyword lists and regex, not clinical NER.
- Evaluation set is small and self-authored.
- Guideline text is the source of truth; always check the linked PDF.

## Data and licence
Guideline content belongs to ICMR / Department of Health Research, Government of India. This repo stores only derived data and links to the official PDFs. Check ICMR's terms before redistributing the documents.
