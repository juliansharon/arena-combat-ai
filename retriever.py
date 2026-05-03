"""
Phase 4: state-aware retrieval.

The retriever is the layer between "raw vector search" and "what the agent
actually sees." Its job is to NARROW the candidate set using metadata
filters BEFORE the embedding-based ranking happens.

This matters because embeddings are imperfect at polarity (full vs low,
near vs far). A pre-filter removes wrong-polarity chunks from contention
entirely, so they can't win by accident.
"""

from dataclasses import dataclass
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


DB_DIR = "./fighting_db"
COLLECTION = "agent_tactics"
EMBED_MODEL = "nomic-embed-text"


@dataclass
class GameState:
    hp: int          # 0-100
    stamina: int     # 0-100
    distance: int    # 1-5
    opp_hp: int      # 0-100


def allowed_intents(state: GameState) -> list[str]:
    """
    Map game state to which tactic categories make sense right now.
    Pure Python rules — no AI. Deterministic and debuggable.
    """
    if state.opp_hp < 25:
        # Finisher mode trumps everything: ignore defense, push for the kill.
        return ["aggressive"]
    if state.hp < 25:
        return ["emergency", "defensive"]
    if state.stamina < 25:
        return ["defensive", "neutral"]
    return ["aggressive", "neutral", "defensive"]


def state_to_query(state: GameState) -> str:
    """
    Translate numeric state into the *vocabulary the manual uses*.
    This is the trick from Phase 3 lesson #3: make the query speak the
    same language as the chunks. We don't send raw JSON to the embedder
    because 'hp: 18' embeds badly — but 'HP is very low' embeds well.
    """
    parts = []
    parts.append("HP is very low" if state.hp < 25 else "HP is healthy")
    parts.append("stamina is depleted" if state.stamina < 25 else "stamina is fine")
    parts.append({1: "in striking range", 2: "in striking range",
                  3: "at mid range", 4: "opponent is far", 5: "opponent is far"}[state.distance])
    parts.append("opponent is nearly dead" if state.opp_hp < 25 else "opponent is healthy")
    return ", ".join(parts)


def retrieve(state: GameState, style: str = "brawler", k: int = 5, quiet: bool = False):
    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=OllamaEmbeddings(model=EMBED_MODEL),
        persist_directory=DB_DIR,
    )

    intents = allowed_intents(state)
    query = state_to_query(state)

    # Chroma 'where' filter syntax: $and / $in for multi-value matching.
    # This runs BEFORE similarity ranking — chunks not matching are invisible.
    where = {
        "$and": [
            {"style": style},
            {"intent": {"$in": intents}},
        ]
    }

    results = store.similarity_search_with_score(query, k=k, filter=where)

    if not quiet:
        print(f"\nSTATE: hp={state.hp} sta={state.stamina} dist={state.distance} opp={state.opp_hp}")
        print(f"  -> allowed intents: {intents}")
        print(f"  -> embedded query:  {query!r}")
        print("-" * 70)
        for doc, score in results:
            print(f"  score={score:.3f}  intent={doc.metadata['intent']:<10} title={doc.metadata['title']}")
    return results


if __name__ == "__main__":
    # Compare with Phase 3 — same scenarios, now state-aware.
    retrieve(GameState(hp=15, stamina=80, distance=2, opp_hp=80))   # critical → emergency only
    retrieve(GameState(hp=90, stamina=100, distance=5, opp_hp=90))  # opening → no emergencies
    retrieve(GameState(hp=60, stamina=18, distance=3, opp_hp=60))   # tired → defensive
    retrieve(GameState(hp=50, stamina=70, distance=1, opp_hp=15))   # finisher → aggressive only
