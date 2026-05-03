"""
Custom character builder.

Composes a combat manual from the user's answers to a set of questions,
then ingests it into Chroma under style="custom". The chosen chunks are
templated (not LLM-generated) so behavior is predictable and the user can
see exactly what their answers produced.

This is "training" in the RAG sense: we're curating the knowledge the
agent retrieves, not adjusting model weights.
"""

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


DB_DIR = "./fighting_db"
COLLECTION = "agent_tactics"
EMBED_MODEL = "nomic-embed-text"
CUSTOM_STYLE = "custom"


# ---- Question schema (sent to frontend as JSON) ------------------------------

QUESTIONS = [
    {
        "id": "aggression",
        "prompt": "How aggressive is your fighter?",
        "options": [
            {"value": "berserker", "label": "Berserker — attack at every chance"},
            {"value": "balanced",  "label": "Balanced — attack when the math is good"},
            {"value": "patient",   "label": "Patient — wait for the opponent to overcommit"},
        ],
    },
    {
        "id": "range",
        "prompt": "Where does your fighter want to be?",
        "options": [
            {"value": "close",  "label": "In their face (distance 1, grapple range)"},
            {"value": "mid",    "label": "Striking range (distance 2)"},
            {"value": "far",    "label": "Kite at distance (3-5)"},
        ],
    },
    {
        "id": "low_hp",
        "prompt": "When your HP is critical, what's your instinct?",
        "options": [
            {"value": "allin",     "label": "All-in — strike for the trade kill"},
            {"value": "defensive", "label": "Wall up — BLOCK and survive"},
            {"value": "escape",    "label": "Escape — DASH away to reset"},
        ],
    },
    {
        "id": "low_stamina",
        "prompt": "When stamina runs low, what do you do?",
        "options": [
            {"value": "block_recover", "label": "BLOCK to recover stamina"},
            {"value": "dash_safety",   "label": "DASH to safer range, then recover"},
            {"value": "push_through",  "label": "Push through — strike anyway"},
        ],
    },
    {
        "id": "finisher",
        "prompt": "How do you close out a fight (opponent at low HP)?",
        "options": [
            {"value": "strike", "label": "Pure STRIKE pressure"},
            {"value": "lock",   "label": "GRAPPLE lock to prevent escape"},
            {"value": "kite",   "label": "Maintain range and chip them out"},
        ],
    },
]


# ---- Chunks each answer contributes ------------------------------------------
# Each (question_id, answer_value) maps to one or more manual chunks.
# Chunks have the same shape as the brawler manual: {intent, title, body}.

CHUNKS_BY_ANSWER: dict[tuple[str, str], list[dict]] = {
    # ---- aggression ----
    ("aggression", "berserker"): [
        {"intent": "aggressive", "title": "Berserker pressure",
         "body": "Attack every single turn that has stamina available. Damage you take is repaid by damage you give. Hesitation loses fights."},
        {"intent": "aggressive", "title": "Trade gladly",
         "body": "Even at low HP, accept trades when stamina is full. Your relentless aggression overwhelms opponents who try to play it safe."},
    ],
    ("aggression", "balanced"): [
        {"intent": "aggressive", "title": "Strike when in range",
         "body": "When distance is 1 or 2 and stamina is above 30, STRIKE. Otherwise reposition or recover."},
        {"intent": "neutral", "title": "Read the situation",
         "body": "Adjust between offense and defense based on current HP, stamina, and opponent state. No fixed rotation."},
    ],
    ("aggression", "patient"): [
        {"intent": "defensive", "title": "Wait for openings",
         "body": "Do not initiate exchanges. BLOCK or DASH defensively until the opponent commits to a bad position, then punish."},
        {"intent": "neutral", "title": "Patience compounds",
         "body": "Skipping turns to recover is rarely wrong. Every turn the opponent overextends is a turn you exploit later."},
    ],

    # ---- range ----
    ("range", "close"): [
        {"intent": "aggressive", "title": "Smother at distance 1",
         "body": "Stay at distance 1 at all costs. GRAPPLE and STRIKE alternate to keep pressure. DASH to close if the opponent retreats."},
        {"intent": "neutral", "title": "Close-range anchor",
         "body": "If opponent is at distance 2 or more, your default is DASH. You cannot win from far away."},
    ],
    ("range", "mid"): [
        {"intent": "neutral", "title": "Striking distance",
         "body": "Distance 2 is your zone. Close enough to STRIKE, far enough to DASH-react if the opponent commits."},
        {"intent": "defensive", "title": "Avoid grapple range",
         "body": "Distance 1 is dangerous if the opponent has GRAPPLE. Stay at 2 unless your STRIKE will land a clean hit."},
    ],
    ("range", "far"): [
        {"intent": "defensive", "title": "Kite at range",
         "body": "Distance 3-5 is your home. STRIKE is risky here — only commit when stamina is full. Default to DASH for repositioning."},
        {"intent": "neutral", "title": "Force them to come",
         "body": "Make the opponent commute to you. Their stamina drains during the chase; yours recovers while you wait."},
    ],

    # ---- low_hp ----
    ("low_hp", "allin"): [
        {"intent": "emergency", "title": "Trade for the kill",
         "body": "When HP is critical, abandon defense entirely. STRIKE every turn you can. Better to die mid-attack than to die blocking."},
    ],
    ("low_hp", "defensive"): [
        {"intent": "emergency", "title": "Wall up at critical HP",
         "body": "When HP is below 25, BLOCK. Recover stamina, absorb hits, look for a clean opening next turn. Surviving the round is winning."},
    ],
    ("low_hp", "escape"): [
        {"intent": "emergency", "title": "Disengage at critical HP",
         "body": "When HP is below 25, DASH to maximum distance. Do not trade. Live to engage on your terms next turn."},
    ],

    # ---- low_stamina ----
    ("low_stamina", "block_recover"): [
        {"intent": "defensive", "title": "Block to recover",
         "body": "When stamina drops below 25, BLOCK. Restoring stamina is more valuable than any single attack."},
    ],
    ("low_stamina", "dash_safety"): [
        {"intent": "defensive", "title": "Dash to safety",
         "body": "When stamina is low, DASH out to distance 4-5 first, then BLOCK. Recovering at striking range is risky."},
    ],
    ("low_stamina", "push_through"): [
        {"intent": "aggressive", "title": "Push through fatigue",
         "body": "Even at low stamina, STRIKE if in range. Reduced damage is better than no damage. Stamina recovers naturally between actions."},
    ],

    # ---- finisher ----
    ("finisher", "strike"): [
        {"intent": "aggressive", "title": "Strike finisher",
         "body": "When opponent HP is below 25, STRIKE every turn you can. Do not waste actions on positioning — finish the fight."},
    ],
    ("finisher", "lock"): [
        {"intent": "aggressive", "title": "Grapple lockdown finisher",
         "body": "When opponent HP is below 25, GRAPPLE at distance 1. Lockdown prevents their escape and grants you a free follow-up STRIKE."},
    ],
    ("finisher", "kite"): [
        {"intent": "aggressive", "title": "Range finisher",
         "body": "When opponent HP is below 25 and you are healthy, maintain distance 3-4 and STRIKE selectively. Deny them any in-range comeback."},
    ],
}


# Personality phrases that get composed into a one-line description
# injected into the LLM system prompt.
PERSONALITY_BY_ANSWER: dict[tuple[str, str], str] = {
    ("aggression", "berserker"): "berserker aggression",
    ("aggression", "balanced"):  "balanced approach",
    ("aggression", "patient"):   "patient counter-puncher",
    ("range", "close"):          "close-range smotherer",
    ("range", "mid"):            "mid-range striker",
    ("range", "far"):            "long-range kiter",
    ("low_hp", "allin"):         "go all-in when wounded",
    ("low_hp", "defensive"):     "wall up when wounded",
    ("low_hp", "escape"):        "escape when wounded",
    ("low_stamina", "block_recover"): "BLOCK to recover stamina",
    ("low_stamina", "dash_safety"):   "DASH to safety on low stamina",
    ("low_stamina", "push_through"):  "push through fatigue",
    ("finisher", "strike"): "STRIKE-pressure finisher",
    ("finisher", "lock"):   "GRAPPLE-lock finisher",
    ("finisher", "kite"):   "range-control finisher",
}


# ---- Builder ----------------------------------------------------------------

def build_character(name: str, answers: dict[str, str]) -> dict:
    """
    Compose a custom manual from `answers`, ingest into Chroma, return
    the style id + a one-line description for the system prompt.

    `answers` maps question_id -> answer_value, e.g.
        {"aggression": "berserker", "range": "close", ...}
    """
    # 1. Collect chunks from every answer
    chunks: list[dict] = []
    personality_parts: list[str] = []
    for qid, ans in answers.items():
        key = (qid, ans)
        if key in CHUNKS_BY_ANSWER:
            chunks.extend(CHUNKS_BY_ANSWER[key])
        if key in PERSONALITY_BY_ANSWER:
            personality_parts.append(PERSONALITY_BY_ANSWER[key])

    if not chunks:
        raise ValueError("no chunks composed — answers did not match any options")

    description = f"CUSTOM ({name}): " + ", ".join(personality_parts) + "."

    # 2. Build LangChain documents
    docs = [
        Document(
            page_content=f"{c['title']}\n{c['body']}",
            metadata={
                "style": CUSTOM_STYLE,
                "intent": c["intent"],
                "title": c["title"],
                "section_index": i,
            },
        )
        for i, c in enumerate(chunks)
    ]

    # 3. Ingest with deterministic IDs so re-building OVERWRITES rather than
    #    duplicating. Same trick as ingest.py.
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=DB_DIR,
    )

    # Wipe any previous custom chunks first — otherwise stale chunks from a
    # past character bleed into the new retrieval.
    try:
        store.delete(where={"style": CUSTOM_STYLE})
    except Exception:
        pass  # collection might not exist yet

    ids = [f"{CUSTOM_STYLE}-{i}" for i in range(len(docs))]
    store.add_documents(documents=docs, ids=ids)

    return {"style": CUSTOM_STYLE, "name": name, "description": description, "chunk_count": len(chunks)}
