"""
Phase 2: ingest a combat manual into Chroma.

Pipeline:
    markdown file
        -> split into sections (one per `## [intent] title` heading)
        -> extract intent tag from heading
        -> embed each section via Ollama
        -> store in Chroma with metadata + deterministic id
"""

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


DB_DIR = "./fighting_db"
COLLECTION = "agent_tactics"
EMBED_MODEL = "nomic-embed-text"


# ---- chunking ---------------------------------------------------------------

# We split on `## ` headers instead of using a generic char-based splitter.
# Why: this manual was *written* with one tactic per section, so each section
# is already a semantically complete chunk. A char splitter would slice
# mid-tactic and embeddings would lose meaning.
SECTION_RE = re.compile(r"^##\s+\[(?P<intent>[a-z]+)\]\s+(?P<title>.+)$", re.MULTILINE)


def split_manual(text: str, style: str) -> list[Document]:
    # Find every header and the text that follows until the next header.
    matches = list(SECTION_RE.finditer(text))
    docs = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        docs.append(
            Document(
                page_content=f"{m['title']}\n{body}",
                metadata={
                    "style": style,
                    "intent": m["intent"],   # aggressive / defensive / emergency / neutral
                    "title": m["title"],
                    "section_index": i,
                },
            )
        )
    return docs


# ---- ingestion --------------------------------------------------------------

def ingest(manual_path: str, style: str) -> None:
    text = Path(manual_path).read_text()
    docs = split_manual(text, style)

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=DB_DIR,
    )

    # Deterministic IDs make re-running this script idempotent: re-ingesting
    # the same manual *updates* existing rows instead of creating duplicates.
    ids = [f"{style}-{d.metadata['section_index']}" for d in docs]
    store.add_documents(documents=docs, ids=ids)

    print(f"ingested {len(docs)} chunks for style={style!r}")
    for d, _id in zip(docs, ids):
        print(f"  [{_id}] intent={d.metadata['intent']:<10} title={d.metadata['title']}")


STYLES = [
    ("manuals/brawler.md", "brawler"),
    ("manuals/ninja.md", "ninja"),
    ("manuals/tank.md", "tank"),
]


if __name__ == "__main__":
    for path, style in STYLES:
        ingest(path, style=style)
