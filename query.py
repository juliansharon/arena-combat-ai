"""
Phase 3: retrieve tactics from Chroma based on a game-state description.

Flow:
    state string -> embed -> Chroma similarity search -> top-k chunks
"""

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


DB_DIR = "./fighting_db"
COLLECTION = "agent_tactics"
EMBED_MODEL = "nomic-embed-text"


def open_store() -> Chroma:
    # Same args as ingest. The embedding function MUST match what was used to
    # ingest — if you ingest with model A and query with model B, the vectors
    # live in different "spaces" and similarity search returns garbage.
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=OllamaEmbeddings(model=EMBED_MODEL),
        persist_directory=DB_DIR,
    )


def search(state: str, k: int = 3) -> None:
    store = open_store()
    # similarity_search_with_score returns (Document, distance).
    # Lower distance = more similar. (Chroma default is L2; closer to 0 = better.)
    results = store.similarity_search_with_score(state, k=k)

    print(f"\nQUERY: {state!r}")
    print("-" * 70)
    for doc, score in results:
        print(f"  score={score:.3f}  intent={doc.metadata['intent']:<10} title={doc.metadata['title']}")
        # Show first 100 chars of body so you can sanity-check relevance
        snippet = doc.page_content.split("\n", 1)[1][:100].replace("\n", " ")
        print(f"    -> {snippet}...")


if __name__ == "__main__":
    # Three deliberately different states. Watch what comes back for each.
    # Notice that the *words* in the query don't appear verbatim in the chunks,
    # yet the right chunks still surface. That's semantic retrieval.
    search("My HP is very low and the opponent still has lots of health")
    search("Opponent is far away and I have full stamina")
    search("I'm out of energy and need to recover")
