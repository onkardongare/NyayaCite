# NyayaCite ⚖️

**Self-correcting Indian legal and consumer rights research copilot.** A portfolio project exploring why legal RAG needs section-aware indexing, verifiable citations, conservative abstention and explicit freshness handling.

> Research and learning prototype, not a lawyer or legal advice. The indexed editions may be outdated, incomplete, or contain PDF extraction errors. Never rely on this tool for rights, liability, deadlines or immediate action without verifying the official text and consulting qualified counsel. Recent court decisions are discovery leads, not verified holdings.

## Architecture

```mermaid
flowchart TD
    PDFs[Official PDFs] --> Parse[Section and subsection boundaries]
    Parse --> Index[Qdrant dense + sparse BM25]
    Q[Question] --> R[Retrieve top 20]
    Index --> R
    R --> Rank[RRF fusion + reranking]
    Rank --> Grade{Relevant evidence and freshness?}
    Grade -->|Insufficient; first attempt| Rewrite[Legal query expansion]
    Rewrite --> R
    Grade -->|Still insufficient or latest law| Web[Optional official-site Tavily discovery]
    Grade -->|Relevant snapshot| Cite[Extract or local LLM summary]
    Web --> Cite
    Cite --> Validate[Check exact quote and section identity]
    Validate --> Out[Stream sources or flag needs verification]
```

### What is implemented

- Three official statutory editions; reproducible PDF ingestion, sequential section parsing, source URL, PDF page span, edition, chapter, section ID, commencement metadata and SHA-256 provenance.
- Qdrant local named-vector collection: dense embeddings + manually weighted BM25 sparse vectors; top-20 prefetch per channel and RRF fusion, reranking and top-five distinct-section selection.
- Default lightweight TF-IDF/LSA embeddings and lexical reranker. Optional `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` neural profile via SentenceTransformers.
- Explicit section and act filters, a bounded LangGraph retrieve/grade/rewrite/web/answer loop, one retry, and official-domain filter for optional Tavily discovery.
- Structured citation objects; exact quote membership and source-ID validation. Default output is statutory excerpts; optional local Ollama generation returns cautious, cited summaries only when the evidence gate passes.
- FastAPI JSON API and streaming NDJSON node updates, with split-screen HTML interface and linked official sources.
- Fifty labeled retrieval questions and a repeatable baseline comparison; automated regression tests.

## Run locally

Python 3.11+ recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python corpus.py --download
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and try “Section 318 BNS”, “Section 55 Maharashtra Rent Control Act”, or “Can a landlord withhold essential services?”. API docs at http://127.0.0.1:8000/docs.

The first query or health request initializes the in-memory index. PDF files and generated corpus are not committed. If downloads fail, obtain the exact official PDFs below, save them as the listed names in `pdfs/`, and run `python corpus.py`. No uploaded private documents or external service keys are included.

| Corpus | Download | Local filename |
|---|---|---|
| Consumer Protection Act, 2019 | [Department of Consumer Affairs Gazette](https://consumeraffairs.gov.in/public/upload/files/CP%20Act%202019_1732700731.pdf) | cpa.pdf |
| Bharatiya Nyaya Sanhita, 2023 | [Ministry of Home Affairs Gazette](https://www.mha.gov.in/files/documents/250883_english_01042024.pdf) | bns.pdf |
| Maharashtra Rent Control Act, 1999 | [Government of Maharashtra reprint dated 7 March 2025](https://lj.maharashtra.gov.in/en/document/the-maharashtra-rent-control-act-1999-text-as-on-7th-march-2025-2/) | rent.pdf |

The India Code PDF endpoints redirected to HTML during development, so the downloader uses other verified government-hosted editions. There are 525 numbered sections (107/358/60) in the extracted snapshots. Exact section boundaries and page extraction quality need specialist review; marginal headings, footnotes, schedules and long provisions remain known limitations. Consumer Protection Act commencement is staggered; no single date is assigned. BNS has an exception to its initial commencement for section 106(2); use official notices for the relevant provision and incident date.

### Optional neural and LLM profiles

```bash
pip install -r requirements-neural.txt
NYAYA_NEURAL=1 uvicorn app:app --host 127.0.0.1 --port 8000
```

Neural mode downloads large Hugging Face weights, increases memory use and startup latency, and requires adequate hardware. The CPU baseline was tested; the neural profile was wired but not benchmarked here.

For optional synthesis, run Ollama locally, pull an available model (e.g., `ollama pull llama3.2:3b`) and set `OLLAMA_MODEL=llama3.2:3b` before starting the API. Default mode does not call an LLM. Citation membership checks do not establish semantic entailment; text may still be misinterpreted.

For optional web search, set `TAVILY_API_KEY` in your shell. Live search is off by default and sends a question to Tavily only after the user opts in. Do not enter personal facts, names, transaction details or sensitive legal circumstances. Returned official links are unverified search leads, not authoritative summaries. No current-law assertion is made solely from dated snapshots.

### API

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"Section 318 BNS","live":false}'
curl -N -X POST http://127.0.0.1:8000/stream \
  -H 'Content-Type: application/json' \
  -d '{"question":"Section 55 Maharashtra Rent Control Act","live":false}'
```

## Evaluation

```bash
python -m unittest -v test_nyayacite
python evaluate.py
# Optional larger neural experiment:
python evaluate.py --neural
```

The 50-question set uses one expected section per query. Some questions have other valid sections; labels are engineering smoke-test judgments rather than independently lawyer-annotated gold labels. Recall@5, MRR@5 and precision@5 compare retrieval strategies. The graph additionally measures citation-section recall and evidence return rate, with median elapsed time. The benchmark is the actual CPU run, not an estimate.

| Strategy | Recall@5 | MRR@5 | Precision@5 | Median query latency (s) |
|---|---:|---:|---:|---:|
| Dense LSA | 0.720 | 0.4740 | 0.145 | 0.0042 |
| Hybrid + lexical reranking | 0.940 | 0.7407 | 0.188 | 0.0098 |

The complete self-correcting graph produced a citation to the expected section in 39/50 questions; its evidence response rate was 46/50, with median latency of 0.0123 seconds. These are local smoke-test measurements, not legal accuracy claims. 
Live Tavily, neural models, Ollama synthesis and Ragas scores were not run without configured services; Ragas faithfulness/context precision are pending rather than invented metrics.

## Repository layout

- `corpus.py`: reproducible ingestion, provenance, section extraction
- `retrieval.py`: Qdrant index, BM25, dense embeddings, RRF, reranking and filtering
- `workflow.py`: LangGraph, bounded correction, web policy and citations
- `app.py` / `index.html`: FastAPI + streaming evidence review interface
- `evaluate.py` / `benchmark.json`: labeled cases and reproducible measurements
- `test_nyayacite.py`: pipeline and API regression tests

## Citation review and historical questions

Each citation contains the section ID and PDF page span. Expand **Read complete indexed section** in the UI, or call `GET /sections/BNS/318`, to inspect the section beyond the short quote. Page spans refer to the indexed section, not necessarily the precise position of the excerpt. Date-specific questions (for example, law in force before 2024) are routed to verification rather than treated as definitive from a snapshot. The full section remains subject to edition, parsing, commencement, and later amendment limitations.

## Optional local Ragas evaluation

```bash
# Export real outputs and the gold-section reference text; no judge calls.
python evaluate_ragas.py --limit 50
# Optionally install the judge; run a configured local Ollama model first.
pip install -r requirements-eval.txt
OLLAMA_MODEL=llama3.2:3b python evaluate_ragas.py --limit 5 --judge-model llama3.2:3b
```

The export contains the graph's graded contexts, expected section text, actual generated claims (only when synthesis succeeded), and the status of each response. Context precision compares ordered graded contexts against the labeled section text, a proxy reference, not a lawyer-written answer. Faithfulness is evaluated only for actual synthesized responses. Empty context, abstentions, invalid claims and judge errors do not become zero or perfect scores; aggregate means include only scored rows and report their counts. No judge runs by default and no judge scores are published without a successful run. The judge endpoint is local Ollama; live search is disabled in evaluation. See the [Ragas metrics documentation](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/context_precision/) for metric interpretation.

Offline CI runs safeguard tests on Python 3.11 and 3.12 without external PDFs or model weights. After corpus extraction run `python -m unittest -v test_nyayacite test_safeguards` for the full suite.

## Interview discussion

Discuss why exact section filters matter, how sparse vs dense ranking differs, why RRF combines ranks rather than scores, how the retry bound prevents runaway loops, and why exact quotes are necessary but not sufficient to establish faithfulness. Explain the limits of training-free LSA and why a neural cross-encoder may help. Run the benchmark, inspect failed questions and improve the dataset rather than claiming 100% legal accuracy.

### Next engineering milestones

1. Verify PDF section spans and provisions against the consolidated India Code editions; add dated amendment and commencement records.
2. Independently label multi-section, jurisdiction-specific and out-of-scope questions; run Ragas judge evaluation with independently annotated references and a documented local model/seed.
3. Index primary court judgments with case identifiers, jurisdiction, date, paragraph locations and later treatment; do not infer precedential effect from search excerpts.
4. Benchmark BGE model profile and compare ablative configurations; add persistent Qdrant and authentication for production.
