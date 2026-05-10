"""
Pretty-print a per-fight log file.

Usage:
    python3 replay.py logs/fight_1234567890_brawler_vs_ninja.jsonl
    python3 replay.py                # default: most recent log
"""

import json
import sys
from pathlib import Path


def replay(path: Path) -> None:
    print(f"\n=== {path.name} ===\n")
    with open(path) as f:
        events = [json.loads(line) for line in f if line.strip()]

    decision_count = 0
    for ev in events:
        evt = ev.get("event")

        if evt == "fight_start":
            print(f"START: {ev['style_a']} vs {ev['style_b']}\n")

        elif evt == "decision":
            decision_count += 1
            s = ev["state"]
            print(f"--- decision #{decision_count}  ({ev['style']})  ---")
            print(f"  state:    hp={s['hp']:3d}  sta={s['stamina']:3d}  dist={s['distance']}  opp_hp={s['opp_hp']:3d}")
            print(f"  intents:  {ev['allowed_intents']}")
            print(f"  retrieved (top {min(3, len(ev['retrieved']))}):")
            for r in ev['retrieved'][:3]:
                print(f"    [{r['intent']:<10}] {r['title']:<28}  score={r['score']:.3f}")
            hints = ev['hints'].replace('\n', ' ').strip()
            print(f"  hints:    {hints[:140]}{'...' if len(hints) > 140 else ''}")
            print(f"  >> MOVE:  {ev['move']}")
            print(f"     why:   {ev['reasoning']}\n")

        elif evt == "fight_end":
            print(f"END: A={ev['final_a_hp']} hp,  B={ev['final_b_hp']} hp")

    print(f"\nTotal decisions logged: {decision_count}")


def latest_log() -> Path | None:
    logs = sorted(Path("logs").glob("fight_*.jsonl"))
    return logs[-1] if logs else None


if __name__ == "__main__":
    if len(sys.argv) > 1:
        replay(Path(sys.argv[1]))
    else:
        path = latest_log()
        if path is None:
            print("No logs found in ./logs/. Run a fight first.", file=sys.stderr)
            sys.exit(1)
        replay(path)
