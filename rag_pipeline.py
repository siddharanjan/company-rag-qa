"""Ingest the documents into Chroma and search them with vectors, BM25 or both."""

import argparse
import json
import os
import re
import time
from functools import cache
from pathlib import Path

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

from chunking import structure_chunks
from fs_tools import list_files
from parsing import load_document

ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "data" / "docs"
RULES_PATH = ROOT / "data" / "access_rules.json"
INDEX_DIR = ROOT / "chroma_db"
COLLECTION = "company_docs"

# checked in this order, so adding a key to .env is enough to switch
PROVIDERS = {
    "COHERE_API_KEY": {
        "base_url": "https://api.cohere.ai/compatibility/v1",
        "embedding_model": "embed-v4.0",
        "answer_model": "command-a-03-2025",
        "judge_model": "command-a-plus-05-2026",
        # trial keys are limited per minute, so the evals pace themselves
        "chat_calls_per_minute": 20,
    },
    "OPENROUTER_API_KEY": {
        "base_url": "https://openrouter.ai/api/v1",
        "embedding_model": "openai/text-embedding-3-small",
        "answer_model": "openai/gpt-4o-mini",
        "judge_model": "openai/gpt-4o-mini",
    },
    "OPENAI_API_KEY": {
        "base_url": None,
        "embedding_model": "text-embedding-3-small",
        "answer_model": "gpt-4o-mini",
        "judge_model": "gpt-4.1",
    },
}

ROLES = ("intern", "employee", "finance_manager", "hr_manager", "executive")
DEFAULT_RULE = {"sensitivity": "restricted", "allowed_roles": ["executive"]}

# with longer lists, weak matches found by both searches outranked strong matches found by one
CANDIDATES = 10
TOP_K = 5
RRF_K = 60


def access_metadata(doc_id, rules):
    rule = rules.get(doc_id, DEFAULT_RULE)
    allowed = rule.get("allowed_roles", DEFAULT_RULE["allowed_roles"])
    unknown = set(allowed) - set(ROLES)
    if unknown:
        raise ValueError(f"{doc_id}: unknown roles {sorted(unknown)}")
    flags = {f"role_{role}": role in allowed for role in ROLES}
    return {"sensitivity": rule.get("sensitivity", DEFAULT_RULE["sensitivity"]), **flags}


def build_chunks(chunker=structure_chunks, docs_dir=DOCS_DIR):
    rules = json.loads(RULES_PATH.read_text())
    chunks = []
    for folder in sorted(path for path in docs_dir.iterdir() if path.is_dir()):
        for file in list_files(str(folder)):
            document = load_document(file["path"])
            access = access_metadata(document["doc_id"], rules)
            chunks.extend({**chunk, **access} for chunk in chunker(document))
    return chunks


def search_text(chunk):
    return f"{chunk['heading_path']}\n\n{chunk['text']}"


def provider():
    """The API key and settings of the first configured provider."""
    for variable, settings in PROVIDERS.items():
        if os.environ.get(variable):
            return os.environ[variable], settings
    raise RuntimeError(f"set one of {', '.join(PROVIDERS)} in .env")


# one client per process, so each call reuses the open connection
@cache
def api_client():
    key, settings = provider()
    return OpenAI(api_key=key, base_url=settings["base_url"])


def embed(texts):
    model = provider()[1]["embedding_model"]
    vectors = []
    # Cohere accepts at most 96 texts per request
    for start in range(0, len(texts), 96):
        response = api_client().embeddings.create(
            model=model, input=texts[start:start + 96], encoding_format="float"
        )
        vectors.extend(item.embedding for item in response.data)
    return vectors


def chroma_client(index_dir):
    return chromadb.PersistentClient(path=str(index_dir), settings=Settings(anonymized_telemetry=False))


def ingest(chunker=structure_chunks, index_dir=INDEX_DIR):
    chunks = build_chunks(chunker)
    vectors = embed([search_text(chunk) for chunk in chunks])

    client = chroma_client(index_dir)
    if COLLECTION in [collection.name for collection in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"embedding_model": provider()[1]["embedding_model"]},
    )
    collection.add(
        ids=[chunk["chunk_id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        embeddings=vectors,
        metadatas=[{key: value for key, value in chunk.items() if key != "text"} for chunk in chunks],
    )
    return chunks


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def reciprocal_rank_fusion(rankings, k=RRF_K):
    scores = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, 1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
    return scores


class Index:
    def __init__(self, index_dir=INDEX_DIR):
        self.collection = chroma_client(index_dir).get_collection(COLLECTION)
        # vectors from another model can have the same size and still be meaningless
        built_with = (self.collection.metadata or {}).get("embedding_model")
        if built_with != provider()[1]["embedding_model"]:
            raise RuntimeError(f"index was built with {built_with}; run: python rag_pipeline.py ingest")
        self._keyword_indexes = {}

    def _keyword_index(self, role):
        # one BM25 index per role, so restricted text cannot shape ranks or term statistics
        if role not in self._keyword_indexes:
            stored = self.collection.get(where={f"role_{role}": True})
            chunks = [
                {**metadata, "text": text}
                for metadata, text in zip(stored["metadatas"], stored["documents"])
            ]
            bm25 = BM25Okapi([tokenize(search_text(chunk)) for chunk in chunks]) if chunks else None
            self._keyword_indexes[role] = bm25, chunks
        return self._keyword_indexes[role]

    def keyword_search(self, question, role, limit=CANDIDATES):
        bm25, chunks = self._keyword_index(role)
        if bm25 is None:
            return []
        scored = sorted(zip(bm25.get_scores(tokenize(question)), chunks), key=lambda pair: -pair[0])
        return [(chunk, float(score)) for score, chunk in scored[:limit] if score > 0]

    def vector_search(self, vector, role, limit=CANDIDATES):
        found = self.collection.query(
            query_embeddings=[vector], n_results=limit, where={f"role_{role}": True}
        )
        return [
            ({**metadata, "text": text}, 1 - distance)
            for metadata, text, distance in zip(
                found["metadatas"][0], found["documents"][0], found["distances"][0]
            )
        ]

    def search(self, question, role, k=TOP_K, mode="hybrid", candidates=CANDIDATES):
        """Return the top chunks this role may read, with per-stage timings in seconds."""
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}")

        timings = {}
        semantic, keyword = [], []
        start = time.perf_counter()

        def lap(stage):
            nonlocal start
            now = time.perf_counter()
            timings[stage] = now - start
            start = now

        if mode in ("semantic", "hybrid"):
            vector = embed([question])[0]
            lap("embed")
            semantic = self.vector_search(vector, role, candidates)
            lap("vector_search")
        if mode in ("keyword", "hybrid"):
            keyword = self.keyword_search(question, role, candidates)
            lap("keyword_search")

        fused = reciprocal_rank_fusion(
            [[chunk["chunk_id"] for chunk, _ in results] for results in (semantic, keyword)]
        )
        chunks = {chunk["chunk_id"]: chunk for chunk, _ in semantic + keyword}
        semantic_scores = {chunk["chunk_id"]: score for chunk, score in semantic}
        keyword_scores = {chunk["chunk_id"]: score for chunk, score in keyword}
        results = [
            {
                **chunks[chunk_id],
                "semantic_score": semantic_scores.get(chunk_id),
                "keyword_score": keyword_scores.get(chunk_id),
                "rrf_score": fused[chunk_id],
            }
            for chunk_id in sorted(fused, key=lambda chunk_id: (-fused[chunk_id], chunk_id))[:k]
        ]
        lap("fusion")
        return results, timings


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="parse, chunk, embed and store the documents")
    search = commands.add_parser("search", help="show the chunks retrieved for a question")
    search.add_argument("question")
    search.add_argument("--role", required=True, choices=ROLES)
    search.add_argument("--mode", default="hybrid", choices=("semantic", "keyword", "hybrid"))
    args = parser.parse_args()

    if args.command == "ingest":
        chunks = ingest()
        print(f"ingested {len(chunks)} chunks from {len({c['doc_id'] for c in chunks})} documents")
        return

    results, _ = Index().search(args.question, args.role, mode=args.mode)
    for result in results:
        semantic, keyword = result["semantic_score"], result["keyword_score"]
        print(
            f"{result['chunk_id']:32s} "
            f"semantic={'-' if semantic is None else format(semantic, '.3f'):6s} "
            f"keyword={'-' if keyword is None else format(keyword, '.2f'):6s} "
            f"{result['heading_path']}"
        )


if __name__ == "__main__":
    main()
