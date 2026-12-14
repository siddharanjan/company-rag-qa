# Company document Q&A

Answers questions about company documents, using only what the asker's role may read. Every claim is cited, and anything the readable documents do not support gets the same refusal.

The 38 documents in `data/docs/` are fictional.

## Setup

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
```

Put one API key in `.env`. The first one found is used, in this order:

| Key | Answers | Embeddings | Eval judge |
|---|---|---|---|
| `COHERE_API_KEY` | command-a-03-2025 | embed-v4.0 | command-a-plus-05-2026 |
| `OPENROUTER_API_KEY` | openai/gpt-4o-mini | openai/text-embedding-3-small | openai/gpt-4o-mini |
| `OPENAI_API_KEY` | gpt-4o-mini | text-embedding-3-small | gpt-4.1 |

The results below were produced with Cohere. The full eval set has not been run with the OpenAI or OpenRouter models.

## Ingest

```sh
python rag_pipeline.py ingest
```

Run it again after changing documents, access rules or the provider.

## Ask a question

```sh
python qa_engine.py "How many days of annual leave do interns get?" --role intern
```

The output is JSON with `question`, `user_role`, `answer`, `citations`, `grounded` and `trace_id`. The trace is written to `traces/<trace_id>.json`, with the filter, retrieved chunks and scores, prompt, answer and latency per stage.

To see retrieval alone:

```sh
python rag_pipeline.py search "salary bands for engineers" --role hr_manager
```

## Roles and access

`data/access_rules.json` lists, for each document, its sensitivity and the roles that may read it. Roles do not inherit from one another. A document with no rule is readable by executives only.

| Role | Documents readable |
|---|---|
| intern | 11 |
| employee | 26 |
| finance_manager | 29 |
| hr_manager | 28 |
| executive | 38 |

The role filter runs inside both searches, before ranking: as a `where` clause in Chroma, and by building a separate BM25 index for each role.

**The role is taken on trust.** Nothing here authenticates the caller. A real service must take the role from the user's login, never from the request.

## How it works

1. `fs_tools.py` finds and loads files. `parsing.py` turns PDF, DOCX, Markdown and TXT into headings, text and tables.
2. `chunking.py` makes one chunk per section, splitting long ones between blocks. Tables stay whole.
3. `rag_pipeline.py` stores the chunks in Chroma and merges vector and BM25 results with reciprocal rank fusion, keeping the top 5.
4. `qa_engine.py` asks the model for claims with source numbers. If any claim lacks a valid one, the whole answer is refused.

## Evals

```sh
python -m evals.run_evals
```

39 questions: 23 answerable, 10 permission traps and 6 unanswerable. The run exits with an error if any limit in `evals/thresholds.json` is missed.

| Metric | Result | Limit |
|---|---|---|
| recall@5 | 1.000 | at least 0.85 |
| MRR | 0.849 | at least 0.70 |
| correctness (answerable questions) | 1.000 | at least 0.80 |
| refusal accuracy (the other 16) | 1.000 | at least 0.80 |
| citation accuracy | 1.000 | at least 0.90 |
| faithfulness | 1.000 | at least 0.90 |
| p50 latency | 1.25 s | reported only |
| p95 latency | 4.76 s | at most 8 s |
| leaks | 0 | none |
| leak rate (share of answers with a leak) | 0.000 | none |

These are one run, on questions written by the author of the documents, and one retrieval setting was chosen using them. Expect lower scores from real users.

A full run makes about 100 API calls and takes a few minutes, because it paces itself to stay under Cohere's trial limit.

## Experiments

`notebooks/experiments.ipynb` compares chunking methods and search modes, and documents one real failure and its fix. Two findings go against the design: on this eval set semantic search alone ranks better than hybrid, and 150-token fixed chunks beat section chunks at position 1 while returning about three times as much text.

```sh
python -m nbconvert --to notebook --execute --inplace notebooks/experiments.ipynb
```

## CI

`.github/workflows/evals.yml` ingests and runs the evals on every pull request. Add the API key as a repository secret under Settings, Secrets and variables, Actions. Pull requests from forks do not receive secrets, so the job fails for them.

## Known limits

- PDF headings are detected by font size. Scanned or multi-column PDFs are not handled.
- Keyword search has no stemming, so "acquire" does not match "acquisition".
- A question that is only partly answerable is refused entirely.
- Citation checks in the code confirm that a source is named, not that it supports the claim. The eval judge checks support.
- Traces for privileged roles contain restricted text. `traces/` is not committed; protect it like the documents.

## Changing documents and dependencies

Edit `data/source.md`, then run `python data/make_docs.py`. New documents also need an entry in `data/access_rules.json`, or only executives will see them.

`requirements.txt` is compiled from `requirements.in`; the commands are at the top of that file. It is locked so that Intel macOS 12 never has to build a package from source.
