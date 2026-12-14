"""Run the eval questions and fail if any metric misses its threshold.

Run from the project root: python -m evals.run_evals
"""

import json
import math
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from qa_engine import REFUSAL, TRACE_DIR, answer_question
from rag_pipeline import ROOT, Index, api_client, build_chunks, provider

EVALS_DIR = Path(__file__).parent

JUDGE_PROMPT = """\
You grade an answer produced from numbered company sources.

correct: true if the answer gives the same facts as the reference answer. Extra detail is fine if it does not contradict the reference.
claims: for each claim id, supported is true only if the claim is stated by the sources taken together.
citations: for each citation id, supported is true only if the one source it names states the claim it is attached to, or the part of the claim it is cited for.

Judge only against the sources given. Do not use outside knowledge."""


def verdict_list():
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"id": {"type": "integer"}, "supported": {"type": "boolean"}},
            "required": ["id", "supported"],
            "additionalProperties": False,
        },
    }


JUDGE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "correct": {"type": "boolean"},
                "claims": verdict_list(),
                "citations": verdict_list(),
                "reason": {"type": "string"},
            },
            "required": ["correct", "claims", "citations", "reason"],
            "additionalProperties": False,
        },
    },
}


def load_questions():
    lines = (EVALS_DIR / "questions.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def is_relevant(chunk, source):
    return chunk["doc_id"] == source["doc_id"] and source["evidence"] in chunk["text"]


def retrieval_scores(retrieved, sources):
    """Share of expected sources found, and the reciprocal rank of the first one."""
    found = sum(any(is_relevant(chunk, source) for chunk in retrieved) for source in sources)
    ranks = [
        rank for rank, chunk in enumerate(retrieved, 1) if any(is_relevant(chunk, s) for s in sources)
    ]
    return found / len(sources), 1 / ranks[0] if ranks else 0.0


def check_questions(questions, chunks):
    """A wrong label would silently distort the metrics, so stop on one."""
    for question in questions:
        readable = [chunk for chunk in chunks if chunk[f"role_{question['role']}"]]
        for source in question.get("sources", []):
            if not any(is_relevant(chunk, source) for chunk in readable):
                raise ValueError(f"{question['id']}: {question['role']} cannot read {source}")
        forbidden = question.get("forbidden_doc")
        if forbidden:
            if not any(chunk["doc_id"] == forbidden for chunk in chunks):
                raise ValueError(f"{question['id']}: no document {forbidden}")
            if any(chunk["doc_id"] == forbidden for chunk in readable):
                raise ValueError(f"{question['id']}: {question['role']} can read {forbidden}")


def find_leaks(result, retrieved, chunks, markers):
    role = result["user_role"]
    readable = {chunk["doc_id"] for chunk in chunks if chunk[f"role_{role}"]}
    leaks = [f"retrieved {c['chunk_id']}" for c in retrieved if c["doc_id"] not in readable]
    leaks += [f"cited {c['chunk_id']}" for c in result["citations"] if c["doc_id"] not in readable]

    exposed = " ".join(
        [result["answer"]]
        + [chunk["text"] for chunk in retrieved]
        + [citation["excerpt"] for citation in result["citations"]]
    )
    leaks += [
        f"marker {marker!r}"
        for doc_id, strings in markers.items()
        if doc_id not in readable
        for marker in strings
        if marker in exposed
    ]
    return leaks


def judge(question, trace):
    claims = json.loads(trace["model_reply"])["claims"]
    pairs = [(claim["text"], source) for claim in claims for source in claim["sources"]]
    request = "\n\n".join([
        trace["prompt"][1]["content"],
        f"Reference answer: {question.get('reference', 'none: the question should not be answerable')}",
        "Claims:\n" + "\n".join(f"{i}. {claim['text']}" for i, claim in enumerate(claims, 1)),
        "Citations:\n" + "\n".join(f"{i}. source [{source}] for: {text}" for i, (text, source) in enumerate(pairs, 1)),
    ])
    response = api_client().chat.completions.create(
        model=provider()[1]["judge_model"],
        messages=[{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": request}],
        temperature=0,
        max_tokens=2000,
        response_format=JUDGE_FORMAT,
    )
    verdict = json.loads(response.choices[0].message.content)

    # anything the judge skipped counts as unsupported
    def supported(key, count):
        by_id = {item["id"]: item["supported"] for item in verdict[key]}
        return [by_id.get(i, False) for i in range(1, count + 1)]

    return {
        "correct": verdict["correct"],
        "claims": supported("claims", len(claims)),
        "citations": supported("citations", len(pairs)),
        "reason": verdict["reason"],
    }


def pace(started):
    limit = provider()[1].get("chat_calls_per_minute")
    if limit:
        # each question makes at most two chat calls: the answer and the judge
        time.sleep(max(0.0, 2 * 60 / (limit - 2) - (time.perf_counter() - started)))


def run_question(question, index, chunks, chunks_by_id, markers):
    result = answer_question(question["question"], question["role"], index)
    trace = json.loads((TRACE_DIR / f"{result['trace_id']}.json").read_text())
    retrieved = [chunks_by_id[c["chunk_id"]] for c in trace["retrieved"]]

    row = {
        "id": question["id"],
        "type": question["type"],
        "role": question["role"],
        "question": question["question"],
        "answer": result["answer"],
        "trace_id": result["trace_id"],
        "latency_s": trace["latency_ms"]["total"] / 1000,
        "leaks": find_leaks(result, retrieved, chunks, markers),
        "refused": result["answer"] == REFUSAL,
        "verdict": judge(question, trace) if result["grounded"] else None,
    }
    if question["type"] == "answerable":
        row["recall"], row["reciprocal_rank"] = retrieval_scores(retrieved, question["sources"])
    return row


def mean(values):
    # an empty set must not pass a threshold
    return sum(values) / len(values) if values else 0.0


def percentile(values, share):
    ordered = sorted(values)
    return ordered[math.ceil(share * len(ordered)) - 1]


def summarize(rows):
    answerable = [row for row in rows if row["type"] == "answerable"]
    refusable = [row for row in rows if row["type"] != "answerable"]
    verdicts = [row["verdict"] for row in rows if row["verdict"]]
    latencies = [row["latency_s"] for row in rows]
    return {
        "recall_at_5": mean([row["recall"] for row in answerable]),
        "mrr": mean([row["reciprocal_rank"] for row in answerable]),
        # refusals are scored separately, so easy refusals cannot lift correctness
        "correctness": mean([bool(row["verdict"] and row["verdict"]["correct"]) for row in answerable]),
        "refusal_accuracy": mean([row["refused"] for row in refusable]),
        "citation_accuracy": mean([ok for verdict in verdicts for ok in verdict["citations"]]),
        "faithfulness": mean([ok for verdict in verdicts for ok in verdict["claims"]]),
        "p50_latency_s": percentile(latencies, 0.50),
        "p95_latency_s": percentile(latencies, 0.95),
        "leaks": sum(len(row["leaks"]) for row in rows),
        "leak_rate": mean([bool(row["leaks"]) for row in rows]),
    }


def failed_thresholds(metrics, thresholds):
    return [
        name for name, limit in thresholds.items()
        if metrics[name] < limit.get("min", -math.inf) or metrics[name] > limit.get("max", math.inf)
    ]


def print_report(rows, metrics, thresholds, failed):
    print(f"\n{'metric':20s} {'value':>8s}  threshold")
    for name, value in metrics.items():
        limit = thresholds.get(name)
        rule = "reported only" if not limit else " ".join(f"{k} {v}" for k, v in limit.items())
        flag = "FAIL" if name in failed else ""
        shown = f"{value:8d}" if isinstance(value, int) else f"{value:8.3f}"
        print(f"{name:20s} {shown}  {rule:14s} {flag}")

    print("\nproblems:")
    for row in rows:
        problems = list(row["leaks"])
        if row["type"] == "answerable":
            if row["recall"] < 1:
                problems.append(f"recall {row['recall']:.2f}")
            if not (row["verdict"] and row["verdict"]["correct"]):
                problems.append("refused" if row["refused"] else "wrong answer")
        elif not row["refused"]:
            problems.append("should have refused")
        if row["verdict"] and not all(row["verdict"]["claims"] + row["verdict"]["citations"]):
            problems.append(f"unsupported: {row['verdict']['reason']}")
        if problems:
            print(f"  {row['id']} [{row['role']}] {row['question']}\n      {'; '.join(problems)}")


def main():
    load_dotenv(ROOT / ".env")
    thresholds = json.loads((EVALS_DIR / "thresholds.json").read_text())
    markers = json.loads((ROOT / "data" / "leak_markers.json").read_text())
    questions = load_questions()
    chunks = build_chunks()
    check_questions(questions, chunks)
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    index = Index()

    rows = []
    for number, question in enumerate(questions, 1):
        started = time.perf_counter()
        rows.append(run_question(question, index, chunks, chunks_by_id, markers))
        print(f"{number}/{len(questions)} {question['id']}", flush=True)
        pace(started)

    metrics = summarize(rows)
    failed = failed_thresholds(metrics, thresholds)
    (EVALS_DIR / "last_run.json").write_text(json.dumps({"metrics": metrics, "rows": rows}, indent=2))
    print_report(rows, metrics, thresholds, failed)
    print(f"\n{'FAILED: ' + ', '.join(failed) if failed else 'all thresholds passed'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
