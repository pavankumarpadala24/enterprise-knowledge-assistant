# Enterprise Knowledge Assistant

An agentic retrieval-augmented generation (RAG) system that answers questions over PDF, text, Markdown and CSV documents, with source citations and a built-in groundedness check.

It combines hybrid retrieval (dense vectors plus BM25), cross-encoder re-ranking and a LangGraph agent that grades its own retrieved context, rewrites queries when retrieval fails, and verifies each answer against its sources.

## Features

- **Ingestion** of PDF, TXT, MD and CSV files, chunked with overlap
- **Embeddings and vector search** with BGE sentence-transformers and a FAISS index
- **Hybrid retrieval** that fuses dense and BM25 rankings with reciprocal rank fusion
- **Cross-encoder re-ranking** of the fused candidates
- **Agentic workflow** in LangGraph: conversation memory, guardrail, multi-query expansion, relevance grading, query-rewrite retry loop, cited generation, groundedness verification
- **Observability**: per-step latency returned with every response and logged
- **Evaluation harness** that compares dense, hybrid and hybrid plus re-rank on hit rate and MRR
- **Serving**: FastAPI backend with Pydantic validation and a Streamlit chat UI, plus a Dockerfile

## Architecture

```mermaid
flowchart TD
    Q[User question] --> C[Condense with chat history]
    C --> G{Guard}
    G -->|small talk| S[Short reply]
    G -->|blocked| R[Refuse]
    G -->|retrieve| E[Multi-query expansion]
    E --> H[Hybrid retrieval: FAISS + BM25, RRF]
    H --> X[Cross-encoder re-rank]
    X --> J{Context relevant?}
    J -->|no, retries left| W[Rewrite query]
    W --> H
    J -->|no, out of retries| F[Fallback: not found]
    J -->|yes| A[Generate cited answer]
    A --> V[Verify groundedness]
```

## Results

Evaluated on 17 hand-written questions over three arXiv papers (Attention Is All You Need, the original RAG paper, Llama 2) and one small policy file, 594 chunks in total. A retrieved chunk counts as correct when it comes from the expected file and contains an expected phrase.

| Retrieval strategy | Hit rate@5 | MRR@5 |
|---|---|---|
| Dense only | 0.706 | 0.569 |
| Hybrid (dense + BM25) | 0.765 | 0.691 |
| Hybrid + cross-encoder re-rank | 0.765 | 0.627 |

The old groundedness result has been withdrawn because fallback responses were counted as supported answers. The retrieval table above measures ranking independently.

What the results show:

- Hybrid retrieval improved on dense-only search, mainly on exact terms such as model and method names.
- The cross-encoder re-ranker did not help on this set. Hit rate stayed the same and MRR fell slightly. The MS MARCO re-ranker is trained on web-search queries, which may suit research-paper questions poorly.

Limitations:

- The set has only 17 questions, so one question moves the hit rate by about 6 points. Treat the differences as indicative, not statistically significant.
- Relevance is judged by file and keyword match, so short keywords make the score somewhat lenient.
- The groundedness check is done by an LLM, so it is a screening signal and not proof of correctness.

## Quick start

Requires Python 3.10 or newer and a free Groq API key from console.groq.com.

```bash
git clone https://github.com/pavankumarpadala24/enterprise-knowledge-assistant.git
cd enterprise-knowledge-assistant
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY="your_key"
```

Start the backend in one terminal:

```bash
uvicorn api:app --port 8000
```

Start the UI in a second terminal:

```bash
source venv/bin/activate
streamlit run app.py
```

Open http://localhost:8501, upload documents in the sidebar, click **Index documents**, and ask questions. The first start downloads the embedding and re-ranker models.

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Service status and whether an index is loaded |
| `/upload` | POST | Upload files and rebuild the index |
| `/ask` | POST | Ask a question with optional chat history |

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which optimizer was used to train the Transformer?"}'
```

The response contains the answer, citations, a groundedness flag, the route taken and a per-step latency trace.

## Reproducing the evaluation

Download the three papers and index them:

```bash
curl -L -o attention.pdf https://arxiv.org/pdf/1706.03762
curl -L -o rag_paper.pdf https://arxiv.org/pdf/2005.11401
curl -L -o llama2.pdf https://arxiv.org/pdf/2307.09288
curl -X POST http://localhost:8000/upload \
  -F "files=@attention.pdf" -F "files=@rag_paper.pdf" -F "files=@llama2.pdf"
```

Then run:

```bash
python evaluation.py --with-agent
```

Questions live in `data/eval/questions.json`. Each entry has a question, an `expected_source` file and an optional `expected_keyword`. Edit the file to evaluate your own documents.

## Answer quality checks

Run `python -m unittest discover -s tests -v` offline. For a separate policy evaluation, index the bundled leave policy and run `python evaluation.py --questions data/eval/policy.json --with-agent` with a configured Groq key. This adds seven factual questions and five deliberately unanswerable cases. Keep the same index when comparing systems.

The API returns an outcome of `answered`, `abstained`, `blocked` or `smalltalk`. Only answers with valid inline citation indices and a positive verifier result can be grounded. The report gives both the fraction of generated answers supported and the fraction of all prompts yielding supported answers. Undefined rates are null. The expected-source check looks for a matching cited file. Reference pattern matching is a literal screening test that can miss paraphrases. Neither check proves an answer is correct. Inspect citations and answer content before drawing conclusions.

## Configuration

Settings are read from environment variables in `config.py`.

| Variable | Default |
|---|---|
| `GROQ_API_KEY` | none, required |
| `LLM_MODEL` | `openai/gpt-oss-120b` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `DOCUMENTS_DIR` | `data/documents` |
| `INDEX_DIR` | `data/index` |

Groq changes its hosted model list over time. If you get a `model_not_found` error, set `LLM_MODEL` to a chat model your key can access.

## Project structure

```
agent.py          LangGraph agent and index build/load helpers
api.py            FastAPI service
app.py            Streamlit chat UI
config.py         Settings
evaluation.py     Retrieval and groundedness evaluation
index_store.py    FAISS + BM25 hybrid index
ingestion.py      Document loading and chunking
llm.py            Groq client wrapper
reranker.py       Cross-encoder re-ranker
Dockerfile        Container image for the API
```

## Docker

```bash
docker build -t knowledge-assistant .
docker run -p 8000:8000 -e GROQ_API_KEY="your_key" knowledge-assistant
```

## Tech stack

Python, LangGraph, LangChain text splitters, sentence-transformers, FAISS, rank-bm25, Groq API (GPT-OSS-120B), FastAPI, Pydantic, Streamlit.
