# Arena Combat

> A turn-based fighting game where AI agents read class-specific combat manuals via RAG to decide their moves. Local-first stack (Ollama + Chroma), animated browser UI, user-composable agent knowledge.

![status](https://img.shields.io/badge/status-portfolio_demo-blue) ![stack](https://img.shields.io/badge/stack-python_·_langchain_·_chromadb_·_ollama_·_fastapi-purple)

![demo](static/demo.gif)

*20-second demo (sped up 6×). Higher-quality MP4: [`static/demo.mp4`](static/demo.mp4).*

---

## What it is

Two AI fighters take alternating turns. Each fighter belongs to a **class** (Brawler / Ninja / Tank / Custom). Every turn, the active fighter:

1. Looks at the game state (own HP, stamina, distance, opponent HP)
2. Retrieves tactical advice from **its class's combat manual** (RAG, filtered by class + tactical intent)
3. Picks one of {STRIKE, BLOCK, DASH, GRAPPLE} via Llama 3.1 (Ollama)
4. The browser plays the move with SVG character animations

Custom characters are built by answering 5 questions in a modal — answers compose a manual that's ingested into Chroma and used by the agent in real time.

---

## Why this exists

Most RAG demos are Q&A over PDFs. This one shows RAG inside a **closed loop**: agents acting on each other's state, with structured rules constraining the LLM, asymmetric knowledge per agent, and user-composable knowledge bases. The point is to demonstrate *system design around an LLM*, not just retrieval.

---

## Architecture

```
USER picks 2 fighters (or builds a custom)
              │
              ▼
   FastAPI (server.py) ──SSE stream──▶ browser (static/index.html)
              │                              ▲
              ▼                              │ animations driven
   fight_events() generator                  │ by event types
   (fight.py)                                │
              │                              │
   each turn ─┴──▶ decide_move(state, style)
                  (agent.py)
                       │
       ┌───────────────┼────────────────┐
       ▼               ▼                ▼
  tactical_hints   retrieve()       Llama 3.1
  (Python rules)   (Chroma:         (Ollama,
                    filter+rank)     temp=0)
                       │
                       ▼
                 ChromaDB
                 (style + intent
                  metadata,
                  nomic-embed-text)
```

### Three-layer decision pipeline

| Layer | What it does | Why it exists |
|---|---|---|
| **Python rules** (`tactical_hints`) | Pre-computes conclusions like *"HP critical → prefer GRAPPLE"* | Small LLMs (7-8B) hallucinate when comparing numbers. Compute once in Python, hand the LLM the answer. |
| **Vector retrieval** (`retrieve`) | Filter by class + tactical intent, then similarity search | Pure vector search returns wrong-polarity chunks (e.g. "low stamina" advice when stamina is full). Metadata filter constrains the candidate pool. |
| **LLM** (`decide_move`) | Picks the move from the constrained candidates | The LLM only does the fuzzy judgment call — not arithmetic, not classification. |

This decomposition is the most important idea in the project. *See `agent.py` for the implementation.*

---

## Quickstart

```bash
# 0. Prereqs
brew install ollama        # or download from ollama.com
ollama pull llama3.1:8b
ollama pull nomic-embed-text

# 1. Setup
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Ingest the combat manuals into Chroma
python3 ingest.py

# 3. Run the server
python3 server.py

# 4. Open http://127.0.0.1:8000 → pick two fighters → START FIGHT
```

There's also a CLI version with a Rich terminal UI:

```bash
python3 fight.py brawler ninja
```

First decision per session takes ~20s (Ollama loads `llama3.1:8b` into RAM). Subsequent decisions are 5–10s.

---

## Project layout

```
arena-combat/
├── manuals/
│   ├── brawler.md       # high HP, slow, trades blows
│   ├── ninja.md         # low HP, fast, hit-and-run
│   └── tank.md          # huge HP, defensive, lockdown
├── ingest.py            # split manuals → embed → Chroma
├── retriever.py         # state-aware retrieval w/ metadata filter
├── agent.py             # decide_move() + tactical hints + per-style prompts
├── fight.py             # game mechanics + fight_events() generator
├── server.py            # FastAPI + SSE
├── static/index.html    # animated arena, char select, custom-builder modal
├── character_builder.py # custom character: answers → manual → Chroma
└── sanity_check.py      # one-shot: confirms Ollama is reachable
```

---

## Custom characters

Click **CUSTOM** in the roster → modal opens with 5 questions:

1. Aggression style (berserker / balanced / patient)
2. Preferred range (close / mid / far)
3. Low-HP instinct (all-in / defensive / escape)
4. Low-stamina response (block / dash / push through)
5. Finisher style (strike / grapple / kite)

Submit → backend (`character_builder.py`):
- Looks up chunks for each chosen answer in `CHUNKS_BY_ANSWER`
- Composes a personality string for the system prompt
- Wipes any prior `style="custom"` chunks from Chroma
- Re-ingests the new chunks with deterministic IDs
- Calls `register_style("custom", description)` so the agent's prompt is updated

The next fight using the CUSTOM slot retrieves only those user-composed chunks. **No fine-tuning, no model weights touched** — this is RAG composition, not gradient training. That distinction matters.

---

## Stack & decisions

| Choice | Why |
|---|---|
| **Ollama** (`llama3.1:8b`, `nomic-embed-text`) | Local, free, no API costs. Cold-start latency is the trade. |
| **ChromaDB** (persistent local SQLite) | Same API as cloud Chroma — easy to swap for production. |
| **LangChain** (light usage) | Used for `OllamaEmbeddings`, `ChatOllama`, `Chroma` adapter, `Document`. Not used as a chain framework — kept the orchestration explicit so the pipeline is debuggable. |
| **FastAPI + SSE** | One-way stream from server → browser. SSE is simpler than WebSocket for this. Sync-to-async bridge done with a thread + queue. |
| **Vanilla HTML/CSS/JS** | No frontend framework. SVG humanoid characters with per-part animations (front arm rotates -85° on STRIKE, both arms cross on BLOCK, etc.). |

---

## What I learned building this

- **Embeddings catch topic, not nuance.** Polarity (full vs empty), numbers ("distance 5" vs "far"), and negation are weak. Fix at the chunk level (vocabulary), query level (rewriting), or pre-filter (metadata) — not by hoping the embedder figures it out.
- **Push deterministic logic out of the LLM.** Every model failure I observed (HP < 20 misread as "above 20", DASHing at distance 1, picking GRAPPLE without checking range) was fixable with a Python `if` and a hint sentence saying *"the conclusion is X."*
- **Hints must encode preconditions.** "STRIKE every turn" is wrong when stamina is 0. Rewriting to *"STRIKE if stamina ≥ 15, otherwise BLOCK"* killed an infinite-stalemate bug.
- **System decomposition > model size.** Same Llama 3.1 produces wildly different fights when the manual + system prompt change. The variance lives in the *RAG layer*, not the model.

---

## Limits / what I'd do next

- **No eval harness.** Win rates per matchup over N fights would be the real proof of concept. ~30 lines using `fight_events()`.
- **Single CUSTOM slot.** Two simultaneous customs would clash. Trivial fix (UUIDs per fighter) but unimplemented.
- **No streaming reasoning.** The browser waits for the full LLM reply. `langchain-ollama`'s `astream()` would let the reasoning panel type out token by token.
- **Manual chunks are hand-written, not LLM-generated.** Deliberate trade — predictable behavior over creative variety. A v2 could use the LLM to expand chunks while keeping intent tags fixed.

---

## Credits

Built as a learning project to internalize RAG design, agent decomposition, and end-to-end shipping (CLI + UI + custom-config). Stack picked for cost and explainability over scale.

## License

Source visible for portfolio review. All rights reserved — please don't copy or repurpose without asking. Reach out if you'd like to use any part of this: julianshrn@gmail.com
