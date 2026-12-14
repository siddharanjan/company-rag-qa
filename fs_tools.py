"""
fs_tools.py - small file system toolkit for working with resume files.

Five tools are exposed:
    read_file       - read a PDF / TXT / MD / DOCX and return its text + metadata
    list_files      - list files in a directory (optionally by extension)
    write_file      - write text to a file, creating folders as needed
    search_in_file  - case-insensitive keyword search with surrounding context
    delete_file     - delete a resume or summary file

Every tool returns plain dicts / lists so the results can be serialised to
JSON and handed straight back to an LLM.
"""

import os
from datetime import datetime

from docx import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md", ".docx")
DELETABLE_DIRS = ("resumes", "summaries")
DELETABLE_EXTENSIONS = SUPPORTED_EXTENSIONS


def _error(message):
    return {"success": False, "error": message}


def _extract_text(filepath):
    """Pull raw text out of a file based on its extension.

    Returns (text, extra_metadata). Raises ValueError for unsupported types.
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext in (".txt", ".md"):
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            return f.read(), {}

    if ext == ".pdf":
        reader = PdfReader(filepath)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip(), {"pages": len(reader.pages)}

    if ext == ".docx":
        doc = Document(filepath)
        lines = [p.text for p in doc.paragraphs]
        # resumes sometimes keep skills/experience in tables, so grab those too
        for table in doc.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n".join(lines).strip(), {"paragraphs": len(doc.paragraphs)}

    raise ValueError(
        "Unsupported file type '{}'. Supported: {}".format(
            ext or "(none)", ", ".join(SUPPORTED_EXTENSIONS)
        )
    )


def read_file(filepath: str) -> dict:
    """Read a resume file (PDF, TXT, MD or DOCX) and return its text content.

    Returns a dict with success, content and metadata (name, extension,
    size in bytes, modified date, word count and, for some formats, page
    or paragraph counts). On failure returns {"success": False, "error": ...}.
    """
    if not os.path.isfile(filepath):
        return _error("File not found: {}".format(filepath))

    try:
        text, extra = _extract_text(filepath)
    except ValueError as e:
        return _error(str(e))
    except Exception as e:  # corrupt pdf, bad zip, permissions, ...
        return _error("Could not read {}: {}".format(filepath, e))

    stat = os.stat(filepath)
    metadata = {
        "filename": os.path.basename(filepath),
        "extension": os.path.splitext(filepath)[1].lower(),
        "size_bytes": stat.st_size,
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        "word_count": len(text.split()),
    }
    metadata.update(extra)

    return {"success": True, "filepath": filepath, "content": text, "metadata": metadata}


def list_files(directory: str, extension: str = None) -> list:
    """List the files in a directory with basic metadata.

    extension is optional and may be given with or without the dot
    ("pdf" or ".pdf"). Returns a list of dicts (name, path, size_bytes,
    modified). If the directory can't be read, a one-item list holding an
    error dict is returned so callers always get a list back.
    """
    if not os.path.isdir(directory):
        return [_error("Directory not found: {}".format(directory))]

    if extension:
        extension = extension.lower()
        if not extension.startswith("."):
            extension = "." + extension

    results = []
    try:
        for name in sorted(os.listdir(directory)):
            path = os.path.join(directory, name)
            if not os.path.isfile(path) or name.startswith("."):
                continue
            if extension and os.path.splitext(name)[1].lower() != extension:
                continue
            stat = os.stat(path)
            results.append(
                {
                    "name": name,
                    "path": path,
                    "size_bytes": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                }
            )
    except OSError as e:
        return [_error("Could not list {}: {}".format(directory, e))]

    return results


def write_file(filepath: str, content: str) -> dict:
    """Write text content to filepath, creating parent folders if needed.

    Overwrites an existing file. Returns {"success": True, ...} or an
    error dict.
    """
    try:
        parent = os.path.dirname(filepath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
    except OSError as e:
        return _error("Could not write {}: {}".format(filepath, e))

    return {
        "success": True,
        "filepath": filepath,
        "bytes_written": len(content.encode("utf-8")),
    }


def search_in_file(filepath: str, keyword: str, context_chars: int = 60) -> dict:
    """Find every occurrence of keyword in a file (case-insensitive).

    Each match comes with `context_chars` characters of text on either
    side, plus the line number it was found on.
    """
    if not keyword or not keyword.strip():
        return _error("Keyword must not be empty")

    result = read_file(filepath)
    if not result["success"]:
        return result

    text = result["content"]
    haystack = text.lower()
    needle = keyword.lower()

    matches = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            break
        end = idx + len(needle)
        before = text[max(0, idx - context_chars):idx]
        after = text[end:end + context_chars]
        matches.append(
            {
                "line": text.count("\n", 0, idx) + 1,
                "match": text[idx:end],
                "context": "...{}[{}]{}...".format(
                    before.replace("\n", " "), text[idx:end], after.replace("\n", " ")
                ),
            }
        )
        start = end

    return {
        "success": True,
        "filepath": filepath,
        "keyword": keyword,
        "match_count": len(matches),
        "matches": matches,
    }


def delete_file(filepath: str) -> dict:
    """Permanently delete one resume or summary file.

    Only files inside DELETABLE_DIRS with a DELETABLE_EXTENSIONS type can be
    removed. Returns {"success": True, ...} or an error dict.
    """
    # realpath resolves ".." and symlinks, so a path can't escape the folders
    target = os.path.realpath(filepath)
    allowed = [os.path.realpath(d) + os.sep for d in DELETABLE_DIRS]

    if not any(target.startswith(folder) for folder in allowed):
        return _error("Can only delete files inside: {}".format(", ".join(DELETABLE_DIRS)))
    if not os.path.isfile(target):
        return _error("File not found: {}".format(filepath))
    if os.path.splitext(target)[1].lower() not in DELETABLE_EXTENSIONS:
        return _error("Can only delete: {}".format(", ".join(DELETABLE_EXTENSIONS)))

    try:
        os.remove(target)
    except OSError as e:
        return _error("Could not delete {}: {}".format(filepath, e))

    return {"success": True, "filepath": filepath, "deleted": True}
