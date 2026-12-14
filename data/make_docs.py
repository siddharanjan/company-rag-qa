"""Render the fictional company documents in source.md to data/docs/."""

from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

DATA_DIR = Path(__file__).parent


def parse_source(text):
    """Return one (doc_id, department, format, blocks) tuple per document."""
    documents = []
    for section in text.split("=== ")[1:]:
        header, *lines = section.strip().splitlines()
        doc_id, department, file_format = (part.strip() for part in header.split("|"))
        documents.append((doc_id, department, file_format, to_blocks(lines)))
    return documents


def to_blocks(lines):
    blocks = []
    for line in lines:
        if line.startswith("|"):
            row = [cell.strip() for cell in line.strip("|").split("|")]
            if blocks and blocks[-1][0] == "table":
                blocks[-1][1].append(row)
            else:
                blocks.append(("table", [row]))
        elif line.startswith("#"):
            marks, title = line.split(" ", 1)
            blocks.append((len(marks), title))
        else:
            blocks.append(("text", line))
    return blocks


def markdown_table(rows):
    header, *body = rows
    divider = ["---"] * len(header)
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, divider, *body])


def write_markdown(path, blocks):
    parts = []
    for kind, value in blocks:
        if kind == "table":
            parts.append(markdown_table(value))
        elif kind == "text":
            parts.append(value)
        else:
            parts.append("#" * kind + " " + value)
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def write_docx(path, blocks):
    document = Document()
    for kind, value in blocks:
        if kind == "table":
            table = document.add_table(rows=len(value), cols=len(value[0]))
            table.style = "Table Grid"
            for row, values in zip(table.rows, value):
                for cell, text in zip(row.cells, values):
                    cell.text = text
        elif kind == "text":
            document.add_paragraph(value)
        else:
            # level 0 is Word's Title style, so "##" maps to Heading 1
            document.add_heading(value, level=kind - 1)
    document.save(path)


def write_pdf(path, blocks):
    styles = getSampleStyleSheet()
    heading_styles = {1: styles["Title"], 2: styles["Heading2"], 3: styles["Heading3"]}
    grid = TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ])

    story = []
    for kind, value in blocks:
        if kind == "table":
            cells = [[Paragraph(escape(text), styles["BodyText"]) for text in row] for row in value]
            story.append(Table(cells, repeatRows=1, style=grid))
        elif kind == "text":
            story.append(Paragraph(escape(value), styles["BodyText"]))
        else:
            story.append(Paragraph(escape(value), heading_styles[kind]))

    # invariant keeps timestamps out, so regenerating does not change the files
    SimpleDocTemplate(str(path), invariant=1).build(story)


WRITERS = {"md": write_markdown, "docx": write_docx, "pdf": write_pdf}


def main():
    source = (DATA_DIR / "source.md").read_text(encoding="utf-8")
    documents = parse_source(source)
    for doc_id, department, file_format, blocks in documents:
        folder = DATA_DIR / "docs" / department
        folder.mkdir(parents=True, exist_ok=True)
        WRITERS[file_format](folder / f"{doc_id}.{file_format}", blocks)
    print(f"wrote {len(documents)} documents to {DATA_DIR / 'docs'}")


if __name__ == "__main__":
    main()
