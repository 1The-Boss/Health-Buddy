import glob
import os
import re
from urllib.parse import urlparse

import chromadb
from sentence_transformers import SentenceTransformer


def read_document(path):
    with open(path, encoding="utf-8") as file:
        text = file.read()

    frontmatter = {}
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        end = next((i for i in range(1, len(lines)) if lines[i].strip() in {"---", "..."}), None)
        if end is not None:
            for line in lines[1:end]:
                match = re.match(
                    r"^(title|url|source_url|source|source_name|publisher|attribution):\s*(.*?)\s*$",
                    line,
                    flags=re.IGNORECASE,
                )
                if match:
                    frontmatter[match.group(1).lower()] = match.group(2).strip().strip("\"'")
            text = "\n".join(lines[end + 1 :])

    heading = re.search(r"(?m)^#\s+(.+?)\s*#*\s*$", text)
    title = frontmatter.get("title") or (heading.group(1).strip() if heading else os.path.splitext(os.path.basename(path))[0])
    source_value = frontmatter.get("source", "")
    source_url = frontmatter.get("url") or frontmatter.get("source_url", "")
    if not source_url and re.match(r"^https?://", source_value, flags=re.IGNORECASE):
        source_url = source_value
    source_host = (urlparse(source_url).hostname or "").removeprefix("www.") if source_url else ""
    source = (
        frontmatter.get("source_name")
        or frontmatter.get("publisher")
        or (source_value if source_value and not source_url else source_host)
        or title
    )
    metadata = {
        "source": source,
        "source_name": source,
        "source_url": source_url,
        "attribution": frontmatter.get("attribution", ""),
        "title": title,
    }
    return metadata, text.strip()


def split_bounded(text, max_chars):
    """Split text into pieces no longer than max_chars, preferring line/word boundaries."""
    remaining = text.strip()
    pieces = []
    while remaining:
        if len(remaining) <= max_chars:
            pieces.append(remaining)
            break
        cut = remaining.rfind("\n", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut <= 0:
            cut = max_chars
        pieces.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    return [piece for piece in pieces if piece]


def document_chunks(path):
    metadata, body = read_document(path)
    title = metadata["title"]
    prefix = f"# {title}\n\n"
    body_limit = 800 - len(prefix)
    if body_limit <= 0:
        raise ValueError(f"Document title is too long to create an 800-character chunk: {path}")

    sections = re.split(r"(?m)(?=^##\s+)", body)
    chunks = []
    for section in sections:
        section = section.strip()
        if section:
            chunks.extend(prefix + piece for piece in split_bounded(section, body_limit))
    return metadata, chunks


def ingest():
    paths = sorted(glob.glob("docs/*.md"))
    col = chromadb.PersistentClient(path="./chroma_db").get_or_create_collection(
        "health_docs", metadata={"hnsw:space": "cosine"}
    )

    if not paths:
        existing_ids = col.get(include=[])["ids"]
        if existing_ids:
            col.delete(ids=existing_ids)
        print("No Markdown sources found in docs/; cleared stale collection entries.")
        return

    chunks = []
    metadatas = []
    ids = []
    for path in paths:
        metadata, doc_chunks = document_chunks(path)
        for section_index, text in enumerate(doc_chunks):
            ids.append(f"{os.path.basename(path)}:{section_index:04d}")
            chunks.append(text)
            metadatas.append({key: value for key, value in metadata.items() if value})

    if not chunks:
        existing_ids = col.get(include=[])["ids"]
        if existing_ids:
            col.delete(ids=existing_ids)
        print("No non-empty Markdown content found in docs/; cleared stale collection entries.")
        return

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks).tolist()
    existing_ids = col.get(include=[])["ids"]
    if existing_ids:
        col.delete(ids=existing_ids)
    col.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )


if __name__ == "__main__":
    ingest()
