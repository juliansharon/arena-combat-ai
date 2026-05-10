"""
Phase 6: closed-loop fight.

Refactored into a generator (`fight_events`) that yields dict events.
Two consumers:
  - fight()         — pretty terminal UI via Rich
  - server.py       — streams events as SSE to a browser
"""

import random
import time
from dataclasses import dataclass, asdict
from typing import Iterator

import structlog
from rich.console import Console
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich.align import Align

from retriever import GameState
from agent import decide_move
from logging_setup import open_fight_log, close_fight_log


log = structlog.get_logger()


console = Console()


@dataclass
class Fighter:
    name: str
    style: str = "brawler"   # brawler | ninja | tank — which manual + system prompt to use
    hp: int = 100
    stamina: int = 100
    blocking: bool = False
    grappled: bool = False


# ---- mechanics --------------------------------------------------------------

def perspective(me: Fighter, opp: Fighter, distance: int) -> GameState:
    return GameState(hp=me.hp, stamina=me.stamina, distance=distance, opp_hp=opp.hp)


def apply_move(actor: Fighter, target: Fighter, move: str, distance: int):
    if actor.grappled:
        actor.grappled = False
        return distance, f"{actor.name} is grappled — turn skipped"

    actor.blocking = False

    if move == "STRIKE":
        if actor.stamina < 15:
            return distance, f"STRIKE failed (stamina {actor.stamina})"
        actor.stamina -= 15
        if distance > 2:
            return distance, f"STRIKE whiffed (distance {distance})"
        dmg = 5 if target.blocking else 20
        if actor.stamina < 30:
            dmg = max(1, int(dmg * 0.4))
        target.hp -= dmg
        return distance, f"hits {target.name} for {dmg} dmg"

    if move == "BLOCK":
        actor.blocking = True
        actor.stamina = min(100, actor.stamina + 25)
        return distance, f"recovers stamina (now {actor.stamina})"

    if move == "DASH":
        if actor.stamina < 5:
            return distance, f"DASH failed (stamina {actor.stamina})"
        actor.stamina -= 5
        new_dist = max(1, distance - 1)
        return new_dist, f"closes in (distance {distance} → {new_dist})"

    if move == "GRAPPLE":
        if distance > 1:
            return distance, f"GRAPPLE failed (distance {distance})"
        if actor.stamina < 15:
            return distance, f"GRAPPLE failed (stamina {actor.stamina})"
        actor.stamina -= 15
        target.hp -= 10
        target.grappled = True
        return distance, f"grapples {target.name} for 10 dmg + skip next turn"

    return distance, f"unknown move {move!r}"


# ---- event generator (the engine) -------------------------------------------

def _state_payload(a: Fighter, b: Fighter, distance: int) -> dict:
    # asdict already includes the style field so the UI can show it.
    return {"a": asdict(a), "b": asdict(b), "distance": distance}


def fight_events(style_a: str = "brawler", style_b: str = "brawler",
                 max_turns: int = 10) -> Iterator[dict]:
    """
    Run a fight, yielding events as they happen. Pure data — no I/O.
    Each fighter has its own style (brawler | ninja | tank) which routes
    to a different combat manual + system prompt during decide_move.
    """
    a = Fighter(name=f"{style_a.capitalize()}-A", style=style_a)
    b = Fighter(name=f"{style_b.capitalize()}-B", style=style_b)
    distance = 2

    fight_id = f"{int(time.time())}_{style_a}_vs_{style_b}"
    log_handler = open_fight_log(fight_id)
    structlog.contextvars.bind_contextvars(fight_id=fight_id)
    log.info("fight_start", style_a=style_a, style_b=style_b)

    try:
        yield {"type": "start", "fight_id": fight_id, **_state_payload(a, b, distance)}
        yield from _run_fight(a, b, distance, max_turns)
    finally:
        log.info("fight_end", final_a_hp=a.hp, final_b_hp=b.hp)
        structlog.contextvars.unbind_contextvars("fight_id")
        close_fight_log(log_handler)


def _run_fight(a: Fighter, b: Fighter, distance: int, max_turns: int) -> Iterator[dict]:
    """The actual turn loop, separated so the wrapper can manage logging
    setup/teardown via try/finally without nesting the loop."""

    for turn in range(1, max_turns + 1):
        order = [(a, b), (b, a)]
        random.shuffle(order)
        first_actor = order[0][0]

        yield {
            "type": "turn",
            "turn": turn,
            "first": first_actor.name,
            **_state_payload(a, b, distance),
        }

        for actor, target in order:
            yield {"type": "thinking", "actor": actor.name}
            decision = decide_move(perspective(actor, target, distance),
                                   style=actor.style, quiet=True)
            distance, log_msg = apply_move(actor, target, decision["move"], distance)
            yield {
                "type": "action",
                "actor": actor.name,
                "target": target.name,
                "move": decision["move"],
                "reasoning": decision["reasoning"],
                "log": log_msg,
                **_state_payload(a, b, distance),
            }
            if target.hp <= 0:
                yield {"type": "win", "winner": actor.name, "turn": turn,
                       **_state_payload(a, b, distance)}
                return

    leader = a.name if a.hp > b.hp else b.name if b.hp > a.hp else "DRAW"
    yield {"type": "timeout", "leader": leader, **_state_payload(a, b, distance)}


# ---- terminal UI consumer ---------------------------------------------------

def _bar(value: int, max_value: int = 100, width: int = 20, kind: str = "hp") -> Text:
    filled = int(width * max(0, value) / max_value)
    if kind == "hp":
        color = "green" if value > 50 else "yellow" if value > 25 else "red"
    else:
        color = "cyan" if value > 30 else "magenta"
    t = Text()
    t.append("█" * filled, style=color)
    t.append("░" * (width - filled), style="grey30")
    t.append(f"  {value:>3}/{max_value}", style="bold white")
    return t


def _fighter_panel(f: dict) -> Panel:
    body = Text()
    body.append("HP  ", style="bold"); body.append_text(_bar(f["hp"], kind="hp"))
    body.append("\nSTA ", style="bold"); body.append_text(_bar(f["stamina"], kind="stamina"))
    if f.get("blocking"): body.append("\n[BLOCKING]", style="bold yellow")
    if f.get("grappled"): body.append("\n[GRAPPLED]", style="bold red")
    border = "red" if f["hp"] < 25 else "yellow" if f["hp"] < 50 else "green"
    return Panel(body, title=f"[bold]{f['name']}[/bold]", border_style=border, width=40)


def fight(style_a: str = "brawler", style_b: str = "ninja", max_turns: int = 10) -> None:
    """Terminal renderer — consumes fight_events and pretty-prints via Rich."""
    console.print(Panel.fit(f"[bold red]⚔  {style_a.upper()} vs {style_b.upper()}  ⚔[/bold red]", border_style="red"))

    for ev in fight_events(style_a, style_b, max_turns):
        if ev["type"] == "turn":
            console.rule(f"[bold cyan]TURN {ev['turn']}[/bold cyan]")
            console.print(Columns([_fighter_panel(ev["a"]), _fighter_panel(ev["b"])]))
            console.print(Align.center(Text(f"⚔  distance: {ev['distance']}", style="bold")))
            console.print(f"[dim]initiative: {ev['first']} acts first[/dim]")

        elif ev["type"] == "thinking":
            console.print(f"[dim]{ev['actor']} consulting the manual...[/dim]")

        elif ev["type"] == "action":
            color = {"STRIKE": "red", "BLOCK": "blue", "DASH": "cyan", "GRAPPLE": "magenta"}.get(ev["move"], "white")
            body = Text()
            body.append(ev["move"], style=f"bold {color}")
            body.append(f"  →  {ev['log']}\n", style="white")
            body.append("reasoning: ", style="dim")
            body.append(ev["reasoning"], style="italic")
            console.print(Panel(body, title=f"[bold]{ev['actor']}[/bold] acts", border_style=color))

        elif ev["type"] == "win":
            console.print(Panel.fit(f"[bold green]🏆  {ev['winner']} WINS at turn {ev['turn']}  🏆[/bold green]", border_style="green"))

        elif ev["type"] == "timeout":
            console.print(Panel.fit(f"[bold yellow]TIME — leader: {ev['leader']} (A:{ev['a']['hp']} vs B:{ev['b']['hp']})[/bold yellow]", border_style="yellow"))


if __name__ == "__main__":
    import sys
    a = sys.argv[1] if len(sys.argv) > 1 else "brawler"
    b = sys.argv[2] if len(sys.argv) > 2 else "ninja"
    fight(a, b)
