"""Split a parsed document into chunks, by structure or by fixed token windows."""

import tiktoken

MAX_TOKENS = 300
FIXED_TOKENS = 150
FIXED_OVERLAP = 30

encoding = tiktoken.get_encoding("cl100k_base")


def count_tokens(text):
    return len(encoding.encode(text))


def render_table(rows):
    header, *body = rows
    divider = ["---"] * len(header)
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, divider, *body])


def structure_chunks(document):
    """One chunk per section. Long sections split between blocks, never inside a table."""
    chunks = []
    headings = {}
    pending = []

    def flush():
        if pending:
            path = [document["title"]] + [headings[level] for level in sorted(headings)]
            chunks.append(_chunk(document, len(chunks), " > ".join(path), "\n\n".join(pending)))
            pending.clear()

    for kind, value in document["blocks"]:
        if kind == "heading":
            flush()
            level, text = value
            for deeper in [existing for existing in headings if existing >= level]:
                del headings[deeper]
            if level > 1:
                headings[level] = text
            continue
        piece = render_table(value) if kind == "table" else value
        if pending and count_tokens("\n\n".join([*pending, piece])) > MAX_TOKENS:
            flush()
        pending.append(piece)
    flush()
    return chunks


def fixed_chunks(document, size=FIXED_TOKENS, overlap=FIXED_OVERLAP):
    """Baseline for the notebook: overlapping windows that ignore structure."""
    parts = []
    for kind, value in document["blocks"]:
        if kind == "heading":
            parts.append(value[1])
        elif kind == "table":
            parts.append(render_table(value))
        else:
            parts.append(value)
    tokens = encoding.encode("\n\n".join(parts))

    chunks = []
    for start in range(0, len(tokens), size - overlap):
        window = encoding.decode(tokens[start:start + size])
        chunks.append(_chunk(document, len(chunks), document["title"], window))
        if start + size >= len(tokens):
            break
    return chunks


def _chunk(document, number, heading_path, text):
    return {
        "doc_id": document["doc_id"],
        "chunk_id": f"{document['doc_id']}#{number:02d}",
        "title": document["title"],
        "department": document["department"],
        "heading_path": heading_path,
        "text": text,
    }
