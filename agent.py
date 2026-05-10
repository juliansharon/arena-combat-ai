"""
Phase 5: state -> retrieval -> LLM -> chosen move.

The LLM does the *picking*. The retriever does the *narrowing*. The rules
in retriever.py do the *gating*. Three layers, one decision.
"""

import json
import re

import structlog
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from retriever import GameState, retrieve, state_to_query, allowed_intents
from logging_setup import setup_logging

setup_logging()
log = structlog.get_logger()


CHAT_MODEL = "llama3.1:8b"
VALID_MOVES = {"STRIKE", "BLOCK", "DASH", "GRAPPLE"}


def tactical_hints(state: GameState) -> str:
    """
    Pre-compute conclusions a small LLM can't be trusted to derive.

    Hints are written in PRIORITY ORDER: hard constraints first (you CANNOT),
    then directives (you SHOULD). Each directive includes its precondition,
    so the LLM never picks an action whose requirement isn't met.

    Why priority matters: earlier we saw "HP CRITICAL → GRAPPLE" override
    "stamina too low → BLOCK" and produce GRAPPLE attempts at distance 2
    forever. Now constraints come first and explicitly tell the LLM what
    its FIRST option is when the directive's precondition fails.
    """
    hints = []

    # ---- HARD CONSTRAINTS (these are CAN'T-DO rules) ------------------------
    if state.stamina < 15:
        hints.append("CANNOT STRIKE or GRAPPLE this turn (stamina < 15). Only BLOCK or DASH are valid.")
    if state.distance > 1:
        hints.append("CANNOT GRAPPLE this turn (need distance 1, currently {}). DASH first to close.".format(state.distance))
    if state.distance > 2:
        hints.append("CANNOT STRIKE this turn (need distance ≤ 2, currently {}). DASH first to close.".format(state.distance))

    # ---- DIRECTIVES (these are SHOULD-DO rules, with preconditions) ---------
    # Each directive specifies an action AND a fallback if the preconditions
    # for the primary action aren't met. This kills the stalemate pattern.

    if state.opp_hp < 25:
        # Finisher — but only if you can actually attack
        if state.stamina >= 15 and state.distance <= 2:
            hints.append("FINISHER MODE — STRIKE now (opponent near death, in range, stamina ok).")
        elif state.stamina < 15:
            hints.append("FINISHER MODE blocked by stamina — BLOCK this turn to recover, then STRIKE next turn.")
        else:
            hints.append("FINISHER MODE blocked by distance — DASH this turn, then STRIKE next turn.")

    elif state.hp < 20:
        # Critical HP — try grapple, but only if in range
        if state.distance == 1 and state.stamina >= 15:
            hints.append("HP CRITICAL — GRAPPLE now (interrupts opponent, buys you a turn).")
        elif state.stamina < 15:
            hints.append("HP CRITICAL but stamina depleted — BLOCK to recover, then GRAPPLE/escape next turn.")
        else:
            hints.append("HP CRITICAL — DASH to distance 1 this turn, then GRAPPLE next turn.")

    elif state.stamina < 25:
        hints.append("Stamina low — BLOCK to recover (STRIKE damage would be reduced 60% anyway).")

    elif state.distance >= 4:
        hints.append("Opponent out of range — DASH to close, do not STRIKE.")

    elif state.distance <= 2 and state.stamina >= 30:
        hints.append("IN STRIKING RANGE with stamina — STRIKE this turn. DASH would be wasted.")

    return "\n".join(f"  - {h}" for h in hints) if hints else "  - (no special conditions)"


_STYLE_DESCRIPTIONS = {
    "brawler": "BRAWLER: high HP, slow, wins by closing distance and trading strikes.",
    "ninja":   "NINJA: low HP, high stamina, wins by hit-and-run at distance 2-3. Avoids trades and BLOCKs only in emergency.",
    "tank":    "TANK: very high HP, slow, wins by attrition. BLOCKs often, GRAPPLEs at distance 1, never chases.",
}


def register_style(style_id: str, description: str) -> None:
    """Add or update a style's system-prompt description at runtime.
    Used by the custom-character builder to register user-defined fighters."""
    _STYLE_DESCRIPTIONS[style_id] = description


def system_prompt_for(style: str) -> str:
    description = _STYLE_DESCRIPTIONS.get(style, f"{style.upper()}: a custom fighter")
    return f"""You are a combat AI for a turn-based fighting game.
You play a {description}

You will be given:
  1. The current game state (your HP, stamina, distance, opponent HP).
  2. Tactical hints (pre-computed facts — treat as ground truth).
  3. Tactical advice retrieved from YOUR class's combat manual.

Your job: pick exactly ONE move from [STRIKE, BLOCK, DASH, GRAPPLE]
that best matches the hints and manual advice for this situation.

Respond with ONLY a JSON object on a single line, no prose, no code fences:
{{"move": "STRIKE", "reasoning": "one sentence citing the manual"}}
"""


def _format_chunks(results) -> str:
    """Format retrieved chunks as a numbered list for the prompt."""
    lines = []
    for i, (doc, score) in enumerate(results, 1):
        lines.append(f"[{i}] ({doc.metadata['intent']}) {doc.page_content}")
    return "\n\n".join(lines)


def _parse_response(raw: str) -> dict:
    """
    LLMs sometimes wrap JSON in code fences or add a sentence before/after.
    Extract the first {...} block and parse it. If anything fails, return
    a safe fallback so the fight loop never crashes on a malformed reply.
    """
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"move": "BLOCK", "reasoning": "fallback: no JSON in LLM reply"}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"move": "BLOCK", "reasoning": "fallback: malformed JSON"}

    move = str(parsed.get("move", "")).upper()
    if move not in VALID_MOVES:
        return {"move": "BLOCK", "reasoning": f"fallback: invalid move {move!r}"}

    return {"move": move, "reasoning": parsed.get("reasoning", "")}


def decide_move(state: GameState, style: str = "brawler", quiet: bool = False) -> dict:
    results = retrieve(state, style=style, quiet=quiet)
    chunks = _format_chunks(results)
    state_summary = state_to_query(state)

    llm = ChatOllama(model=CHAT_MODEL, temperature=0)

    user_msg = f"""GAME STATE:
  hp={state.hp}, stamina={state.stamina}, distance={state.distance}, opponent_hp={state.opp_hp}
  summary: {state_summary}

TACTICAL HINTS (these are facts, not suggestions — follow them):
{tactical_hints(state)}

RETRIEVED TACTICS FROM YOUR {style.upper()} MANUAL:
{chunks}

Pick the best move now. The hints above override any conflicting tactic."""

    response = llm.invoke([
        SystemMessage(content=system_prompt_for(style)),
        HumanMessage(content=user_msg),
    ])
    decision = _parse_response(response.content)

    # Structured audit log: one JSON line per decision capturing everything
    # we'd need to debug a misbehaving turn after the fact.
    log.info(
        "decision",
        style=style,
        state={
            "hp": state.hp,
            "stamina": state.stamina,
            "distance": state.distance,
            "opp_hp": state.opp_hp,
        },
        allowed_intents=allowed_intents(state),
        retrieved=[
            {
                "title": d.metadata["title"],
                "intent": d.metadata["intent"],
                "score": float(s),
            }
            for d, s in results
        ],
        hints=tactical_hints(state),
        move=decision["move"],
        reasoning=decision["reasoning"],
    )

    if not quiet:
        print(f"\n>>> [{style}] DECISION: {decision['move']}")
        print(f"    reasoning: {decision['reasoning']}")
    return decision


if __name__ == "__main__":
    # quick smoke test across styles
    state = GameState(hp=50, stamina=70, distance=2, opp_hp=50)
    for style in ("brawler", "ninja", "tank"):
        decide_move(state, style=style)
