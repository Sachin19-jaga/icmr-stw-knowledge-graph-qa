# Resume, GitHub and portfolio copy

## Resume bullets (pick 2-3)
- Built a Graph-RAG clinical Q&A system over 188 official ICMR treatment guidelines: scraped and parsed 200 PDFs into a **15.6k-node / 55k-edge knowledge graph** (Neo4j-loadable) covering conditions, drugs, doses, tests, symptoms and referral rules.
- Designed guideline-routing retrieval (synonym expansion, entity linking, TF-IDF + graph evidence, bundle de-duplication) reaching **98% top-1 / 100% top-3** guideline accuracy on a 60-question test set.
- Integrated Gemini to generate answers grounded only in retrieved excerpts with page-level citations; shipped a Flask web UI with clickable source citations and an extractive fallback.

Tech line: Python, PyMuPDF, NetworkX, Neo4j, TF-IDF, Gemini API, Flask, Docker.

## One-line pitch
Ask a clinical question, get an answer cited to the exact ICMR guideline, section and page.

## GitHub
- Repo name: `icmr-stw-knowledge-graph-qa`
- Description: "Graph-RAG clinical Q&A over 188 ICMR Standard Treatment Workflows - 15.6k-node knowledge graph, cited answers"
- Topics: knowledge-graph, rag, neo4j, healthcare, nlp, gemini, python, flask
- Before pushing: confirm `.env` is not committed, add a screenshot at `docs/demo.png`, do not commit `data/pdfs/`.

## Portfolio case study (short)
**Problem.** Treatment guidance in India is published as hundreds of flowchart-style PDFs that are hard to search. Clinicians need the right workflow quickly, with a source they can verify.

**Approach.** 1) Scraped and downloaded the official STW PDFs. 2) Split them into page-tagged statements and extracted clinical entities (drugs, doses, tests, symptoms, thresholds, referral levels, ICD codes). 3) Built a typed knowledge graph linking guidelines, sections, statements and entities. 4) Routed each question to the right guideline using synonym expansion, entity linking and graph evidence, then ranked statements inside it by intent (dose, diagnosis, referral, treatment). 5) Generated a short answer with Gemini from the retrieved excerpts only, with citations and a refusal path.

**Result.** 15,590 nodes and 54,881 edges; correct guideline first on 59 of 60 test questions; answers in a few seconds with clickable page-level sources.

**What I learned / would improve.** Flowchart PDFs lose structure in plain text extraction, so a layout-aware parser or vision model would improve excerpts. Clinical NER would replace keyword lists. A clinician-reviewed test set would replace my self-written one. Embedding-based retrieval could complement TF-IDF.

**Honest caveats.** Self-authored evaluation; demo only, not clinical advice.

## Be ready to explain in interviews
Why a graph rather than plain vector search; how bundle PDFs were de-duplicated; how guideline routing works; why the LLM is restricted to retrieved excerpts; the main failure modes.
