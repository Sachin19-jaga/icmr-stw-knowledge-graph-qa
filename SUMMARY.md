# ICMR STW Knowledge-Graph Clinical Q&A - Summary

**Data:** 200 official PDFs scraped from icmr.gov.in/standard-treatment-workflows-stws (list in data/urls.txt); 188 clinical workflows used (admin/non-clinical files excluded; combined-specialty bundles de-duplicated against individual workflows).

**Graph:** 15,590 nodes / 54,881 edges (requirement: >14,000).
Statement 9,329 | Section 2,267 | Term 1,759 | Reference 637 | Dose 403 | Guideline 188 | Condition 188 | Drug 178 | Duration 125 | ICD-10 104 | Threshold 95 | Investigation 93 | Symptom 88 | ReferralLevel 85 | Specialty 22 | Frequency 16 | Route 13.
Key relations: ABOUT, HAS_SECTION, HAS_STATEMENT, FROM_GUIDELINE, NEXT, TREATED_WITH, DIAGNOSED_BY, PRESENTS_WITH, DOSED_AS, REFER_TO, MENTIONS_*, CITES.

**Retrieval (Graph-RAG):** question -> synonym expansion + entity linking -> guideline scoring (TF-IDF on title/profile + graph evidence, bundles down-weighted) -> intent-aware statement ranking inside top guidelines -> de-duplicated, cited answer (guideline, section, page, PDF URL). Optional Gemini/Claude writes the final answer from only the retrieved excerpts (GEMINI_API_KEY).

**Evaluation:** 60 hand-written questions, correct guideline first for 59 (98%), in top 3 for 60 (100%) - see data/eval_result.txt. Sample outputs: data/sample_answers.md.

**Limitations:** keyword/regex entity extraction (no clinical NER); flowchart PDFs yield some merged fragments; self-written test set; Neo4j loader (src/load_neo4j.py) provided but not run; LLM step untested without a key. Not for clinical use.
