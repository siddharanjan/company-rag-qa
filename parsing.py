"""Turn PDF, DOCX, Markdown and plain text files into headings, text and tables.

Every parser returns a list of (kind, value) blocks in reading order:
("heading", (level, text)), ("text", str) or ("table", rows).
"""

import re
from collections import Counter
from pathlib import Path

import docx
import pdfplumber
from docx.table import Table

from fs_tools import read_file


def load_document(path):
    path = Path(path)
    result = read_file(str(path))
    if not result["success"]:
        raise RuntimeError(result["error"])

    # read_file returns flat text, which is enough for Markdown and plain text only
    extension = path.suffix.lower()
    if extension == ".md":
        blocks = parse_markdown(result["content"])
    elif extension == ".txt":
        blocks = parse_text(result["content"])
    elif extension == ".docx":
        blocks = parse_docx(path)
    elif extension == ".pdf":
        blocks = parse_pdf(path)
    else:
        raise ValueError(f"no parser for {path.name}")

    titles = [value[1] for kind, value in blocks if kind == "heading" and value[0] == 1]
    return {
        "doc_id": path.stem,
        "title": titles[0] if titles else path.stem,
        "department": path.parent.name,
        "blocks": blocks,
    }


def parse_markdown(text):
    blocks = []
    paragraph, table = [], []

    def flush():
        if paragraph:
            blocks.append(("text", "\n".join(paragraph)))
            paragraph.clear()
        if table:
            blocks.append(("table", list(table)))
            table.clear()

    for line in text.splitlines():
        line = line.strip()
        if line.startswith("|"):
            if paragraph:
                flush()
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            is_divider = all(cell and set(cell) <= {"-", ":"} for cell in cells)
            if not is_divider:
                table.append(cells)
        elif line.startswith("#"):
            flush()
            marks, title = line.split(" ", 1)
            blocks.append(("heading", (len(marks), title.strip())))
        elif line:
            if table:
                flush()
            paragraph.append(line)
        else:
            flush()
    flush()
    return blocks


def parse_text(text):
    # plain text has no markup, so blank lines are the only structure
    return [("text", part.strip()) for part in re.split(r"\n\s*\n", text) if part.strip()]


def parse_docx(path):
    blocks = []
    for item in docx.Document(path).iter_inner_content():
        if isinstance(item, Table):
            blocks.append(("table", [[cell.text.strip() for cell in row.cells] for row in item.rows]))
            continue
        text = item.text.strip()
        if not text:
            continue
        style = item.style.name
        if style == "Title":
            blocks.append(("heading", (1, text)))
        elif style.startswith("Heading "):
            blocks.append(("heading", (int(style.split()[1]) + 1, text)))
        else:
            blocks.append(("text", text))
    return blocks


def parse_pdf(path):
    with pdfplumber.open(path) as pdf:
        pages = [_page_items(page) for page in pdf.pages]

    # PDFs carry no heading tags, so anything larger than body text is a heading
    sizes = Counter()
    for page in pages:
        for item in page:
            if item["kind"] == "line":
                sizes[item["size"]] += len(item["text"])
    body_size = sizes.most_common(1)[0][0]
    heading_sizes = sorted((size for size in sizes if size > body_size), reverse=True)

    blocks = []
    previous = None
    for page in pages:
        for position, item in enumerate(page):
            if item["kind"] == "table":
                rows = item["rows"]
                continues = position == 0 and blocks and blocks[-1][0] == "table"
                if continues and len(rows[0]) == len(blocks[-1][1][0]):
                    header = blocks[-1][1][0]
                    blocks[-1][1].extend(rows[1:] if rows[0] == header else rows)
                else:
                    blocks.append(("table", rows))
            elif item["size"] in heading_sizes:
                level = heading_sizes.index(item["size"]) + 1
                blocks.append(("heading", (level, item["text"])))
            else:
                wrapped = (
                    previous is not None
                    and previous["kind"] == "line"
                    and previous["size"] == item["size"]
                    and 0 <= item["top"] - previous["bottom"] < item["size"] / 2
                )
                if wrapped:
                    blocks[-1] = ("text", f"{blocks[-1][1]} {item['text']}")
                else:
                    blocks.append(("text", item["text"]))
            previous = item
        previous = None
    return blocks


def _page_items(page):
    """Text lines and tables of one page, top to bottom."""
    tables = page.find_tables()

    def outside_tables(obj):
        x = (obj["x0"] + obj["x1"]) / 2
        y = (obj["top"] + obj["bottom"]) / 2
        return not any(
            left <= x <= right and top <= y <= bottom
            for left, top, right, bottom in (table.bbox for table in tables)
        )

    items = [
        {
            "kind": "line",
            "top": line["top"],
            "bottom": line["bottom"],
            "text": line["text"],
            "size": round(line["chars"][0]["size"], 1),
        }
        for line in page.filter(outside_tables).extract_text_lines()
    ]
    for table in tables:
        rows = [[" ".join((cell or "").split()) for cell in row] for row in table.extract()]
        items.append({"kind": "table", "top": table.bbox[1], "rows": rows})
    return sorted(items, key=lambda item: item["top"])
