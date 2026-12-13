#!/usr/bin/env python3
"""SLASH_ROYALE live HUD for OBS / Instagram Reels framing.

Clean dark rich.live dashboard (read-only tail of the newest
artifacts/fl_everlight_t*_live.jsonl + newest phase2_smoke*/training log).
Never writes to, locks, or modifies bot/training files.

Usage:
  .venv/bin/python hog26/recording/live_hud.py            # live tail
  .venv/bin/python hog26/recording/live_hud.py --demo     # sample data
  .venv/bin/python hog26/recording/live_hud.py --demo --once   # one frame, exit 0
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import deque
from pathlib import Path

try:
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
except ImportError:
    print("ERROR: 'rich' not installed. Run: .venv/bin/python -m pip install rich",
          file=sys.stderr)
    raise SystemExit(2)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = PROJECT_ROOT / "artifacts"
HEADER = "SLASH_ROYALE // 2.6 HOG CYCLE RL BOT (17.4M LSTM)"

UPD_RE = re.compile(
    r"upd(\d+).*?anchor_g=([\d.eE+-]+)\s+anchor_c=([\d.eE+-]+)\s+"
    r"step_g=([\d.eE+-]+)\s+step_c=([\d.eE+-]+).*?"
    r"FB=([\d.]+)\s+Cannon=([\d.]+)\s+Hog=([\d.]+)")
V80_RE = re.compile(r"v80/\S+.*?won=([01])")
EVO_CARDS = ("Cannon", "Skeletons")  # Evo Cannon / Evo Skeletons share base names


def newest_file(patterns: list[str]) -> Path | None:
    found: list[Path] = []
    for pat in patterns:
        found.extend(ARTIFACTS.glob(pat))
    found = [p for p in found if p.is_file()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


class LiveTail:
    """Incremental read-only tail of the live .jsonl (plays + session W-L)."""

    def __init__(self) -> None:
        self.path: Path | None = None
        self.offset = 0
        self.plays: deque = deque(maxlen=6)
        self.card_counts: dict[str, int] = {}
        self.session_wins = 0
        self.session_losses = 0
        self.last_tick: int | None = None

    def _ingest(self, chunk: bytes) -> None:
        for raw in chunk.splitlines():
            if b'"play"' not in raw[:80] and b'"won"' not in raw[:120]:
                continue  # skip heavy frame records fast
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            if rec.get("kind") == "play" and rec.get("card"):
                card = str(rec["card"])
                self.card_counts[card] = self.card_counts.get(card, 0) + 1
                self.last_tick = rec.get("tick", self.last_tick)
                self.plays.append(rec)
            elif rec.get("kind") in ("result", "game_end", "end") and "won" in rec:
                if rec["won"] == 1:
                    self.session_wins += 1
                elif rec["won"] == 0:
                    self.session_losses += 1

    def poll(self) -> None:
        path = newest_file(["fl_everlight_t*_live.jsonl"])
        if path is None:
            return
        try:
            size = path.stat().st_size
            if path != self.path or size < self.offset:  # new file / rotated
                self.path, self.offset = path, 0
                self.plays.clear()
                self.card_counts.clear()
            if size == self.offset:
                return
            with open(path, "rb") as fh:
                fh.seek(self.offset)
                chunk = fh.read()
                self.offset = fh.tell() - (len(chunk) - chunk.rfind(b"\n") - 1
                                             if chunk and not chunk.endswith(b"\n")
                                             else 0)
                self._ingest(chunk)
        except Exception:
            return  # read-only best effort; HUD never crashes on partial writes


def _num(rec: dict, *keys: str) -> str:
    for k in keys:
        if rec.get(k) is not None:
            try:
                return f"{float(rec[k]):.1f}"
            except Exception:
                return str(rec[k])
    return "—"


def parse_training() -> dict:
    """Latest PPO update + KL + per-game counts + win% vs frozen v80."""
    out = {"update": None, "gate_kl": None, "cand_kl": None, "anchor_gate_kl": None,
           "anchor_cand_kl": None, "fb": None, "cannon": None, "hog": None,
           "v80_wins": 0, "v80_losses": 0, "source": None}

    log = newest_file(["phase2_smoke*.log", "phase2_overnight/train.log",
                       "Everlight_phase2_overnight/train.log", "*overnight*/train.log"])
    if log is not None:
        try:
            tail = log.read_bytes()[-2_000_000:].decode("utf-8", "replace")
        except Exception:
            tail = ""
        for m in UPD_RE.finditer(tail):
            out.update(update=int(m.group(1)), anchor_gate_kl=float(m.group(2)),
                       anchor_cand_kl=float(m.group(3)), gate_kl=float(m.group(4)),
                       cand_kl=float(m.group(5)), fb=float(m.group(6)),
                       cannon=float(m.group(7)), hog=float(m.group(8)),
                       source=log.name)
        for won in V80_RE.findall(tail):
            if won == "1":
                out["v80_wins"] += 1
            else:
                out["v80_losses"] += 1

    if out["update"] is None:  # structured fallback: newest history/smoke JSON
        hist = newest_file(["phase2_overnight/history.json",
                            "Everlight_phase2_overnight/history.json",
                            "phase2_smoke*.json"])
        if hist is not None:
            try:
                data = json.loads(hist.read_text())
                rows = data.get("history", []) if isinstance(data, dict) else data
                if rows:
                    r = rows[-1]
                    out.update(update=r.get("update"),
                               gate_kl=r.get("step_gate_kl", r.get("gate_kl")),
                               cand_kl=r.get("step_cand_kl", r.get("cand_kl")),
                               anchor_gate_kl=r.get("anchor_gate_kl"),
                               anchor_cand_kl=r.get("anchor_cand_kl"),
                               fb=r.get("fb_per_game"), cannon=r.get("cannon_per_game"),
                               hog=r.get("hog_per_game"), source=hist.name)
            except Exception:
                pass
    return out


def fmt_kl(v) -> str:
    return "—" if v is None else f"{float(v):.6f}"


def build_panels(state: dict):
    plays = state["plays"]  # oldest -> newest, show newest first
    feed = Table.grid(expand=True)
    feed.add_column("CARD", style="bold white", min_width=14)
    feed.add_column("TILE", style="cyan", min_width=12)
    feed.add_column("TICK", style="white", min_width=8)
    feed.add_column("LATENCY", style="yellow", min_width=10)
    for p in reversed(plays):
        try:
            tile = f"({float(p.get('x', 0)) / 1000:.1f}, {float(p.get('y', 0)) / 1000:.1f})"
        except Exception:
            tile = "—"
        lat = _num(p, "latency_ms", "infer_ms", "step_ms", "latency", "ms")
        feed.add_row(f"[bold]{p.get('card', '?')}[/bold]", tile,
                     str(p.get("tick", "—")), f"{lat} ms" if lat != "—" else "—")
    if not plays:
        feed.add_row("[dim]waiting for battle…[/dim]", "", "", "")

    def evo_line(card: str) -> str:
        n = state["card_counts"].get(card, 0)
        return f"{card}: {n} played  →  cycle {n % 3}/3  (next Evo in {3 - n % 3})"

    from rich.console import Group

    footer = Text.from_markup(
        f"[bold yellow]Evo Cannon[/bold yellow] {state['card_counts'].get('Cannon', 0)}"
        f" · cycle [bold]{state['card_counts'].get('Cannon', 0) % 3}/3[/bold]"
        f"      [bold yellow]Evo Skeletons[/bold yellow] "
        f"{state['card_counts'].get('Skeletons', 0)}"
        f" · cycle [bold]{state['card_counts'].get('Skeletons', 0) % 3}/3[/bold]\n"
        f"[white]{evo_line('Cannon')}[/white]\n"
        f"[white]{evo_line('Skeletons')}[/white]\n"
        f"Session: [bold green]{state['wins']}W[/bold green] – "
        f"[bold red]{state['losses']}L[/bold red]")
    battle = Panel(
        Group(feed, Text(""), footer),
        title="[bold white]LIVE BATTLE FEED[/bold white]",
        border_style="bright_cyan", padding=(0, 1))

    tr = state["training"]
    v80_total = tr["v80_wins"] + tr["v80_losses"]
    v80_pct = f"{100 * tr['v80_wins'] / v80_total:.1f}%" if v80_total else "—"
    train_grid = Table.grid(expand=True)
    train_grid.add_column(style="bold white", min_width=24)
    train_grid.add_column(style="yellow", min_width=20)
    for label, value in [
        ("PPO UPDATE", "—" if tr["update"] is None else str(tr["update"])),
        ("GATE KL (step)", fmt_kl(tr["gate_kl"])),
        ("CAND KL (step)", fmt_kl(tr["cand_kl"])),
        ("FIREBALL / GAME", "—" if tr["fb"] is None else f"{float(tr['fb']):.1f}"),
        ("CANNON / GAME", "—" if tr["cannon"] is None else f"{float(tr['cannon']):.1f}"),
        ("HOG / GAME", "—" if tr["hog"] is None else f"{float(tr['hog']):.1f}"),
        ("WIN% vs FROZEN v80", f"{v80_pct}  ({tr['v80_wins']}-{tr['v80_losses']})"),
    ]:
        train_grid.add_row(label, f"[bold]{value}[/bold]")
    training = Panel(train_grid, title="[bold white]TRAINING TELEMETRY[/bold white]",
                     subtitle=f"[dim]anchor KL  gate {fmt_kl(tr['anchor_gate_kl'])}"
                              f" · cand {fmt_kl(tr['anchor_cand_kl'])}[/dim]",
                     border_style="bright_magenta", padding=(0, 1))

    status = Panel(
        Text.from_markup(
            f"Source: [bold]{state['battle_source']}[/bold]"
            f"  ·  Log: [bold]{state['training_source']}[/bold]\n"
            f"Tick: [bold]{state['last_tick'] if state['last_tick'] is not None else '—'}[/bold]"
            f"   ·   Mode: [bold yellow]{state['mode']}[/bold yellow]"
            f"   ·   {time.strftime('%H:%M:%S')}"),
        title="[bold white]STATUS[/bold white]", border_style="bright_yellow",
        padding=(0, 1))

    header = Panel(Text(HEADER, style="bold white on dark_red", justify="center"),
                   border_style="bright_red", padding=(0, 1))
    return [header, battle, training, status]


def render_group(panels):
    group = Table.grid(expand=True)
    group.add_column()
    for p in panels:
        group.add_row(p)
    return group


def demo_state(frame: int) -> dict:
    plays = [
        {"card": "HogRider", "x": 9000, "y": 21000, "tick": 1280 + frame, "latency_ms": 11.2},
        {"card": "Cannon", "x": 8500, "y": 14500, "tick": 1315 + frame, "latency_ms": 10.4},
        {"card": "Fireball", "x": 12500, "y": 22500, "tick": 1348 + frame, "latency_ms": 12.7},
        {"card": "Skeletons", "x": 14500, "y": 15500, "tick": 1388 + frame, "latency_ms": 9.8},
        {"card": "IceSpirits", "x": 9500, "y": 18500, "tick": 1421 + frame, "latency_ms": 10.9},
        {"card": "HogRider", "x": 14000, "y": 23500, "tick": 1459 + frame, "latency_ms": 11.6},
    ]
    return {
        "plays": plays,
        "card_counts": {"Cannon": 14, "Skeletons": 11, "HogRider": 23, "Fireball": 8},
        "wins": 3, "losses": 1, "last_tick": 1459 + frame,
        "battle_source": "DEMO fl_everlight_t5_live.jsonl",
        "training_source": "DEMO phase2_smoke4.log",
        "mode": "DEMO — sample data",
        "training": {"update": 42, "gate_kl": 0.000461, "cand_kl": 0.000537,
                     "anchor_gate_kl": 0.001101, "anchor_cand_kl": 0.001480,
                     "fb": 2.6, "cannon": 5.4, "hog": 4.9,
                     "v80_wins": 13, "v80_losses": 8},
    }


def live_state(tail: LiveTail) -> dict:
    tr = parse_training()
    return {
        "plays": list(tail.plays),
        "card_counts": dict(tail.card_counts),
        "wins": tail.session_wins, "losses": tail.session_losses,
        "last_tick": tail.last_tick,
        "battle_source": tail.path.name if tail.path else "none found",
        "training_source": tr["source"] or "none found",
        "mode": "LIVE",
        "training": tr,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SLASH_ROYALE recording HUD")
    ap.add_argument("--demo", action="store_true", help="render realistic sample data")
    ap.add_argument("--once", action="store_true", help="print one frame and exit 0")
    ap.add_argument("--interval", type=float, default=1.0, help="refresh seconds")
    args = ap.parse_args()

    console = Console()
    tail = None if args.demo else LiveTail()
    frame = 0

    def current():
        if args.demo:
            return demo_state(frame)
        tail.poll()
        return live_state(tail)

    try:
        if args.once:
            console.print(render_group(build_panels(current())))
            return 0
        with Live(render_group(build_panels(current())), console=console,
                  refresh_per_second=4, screen=False) as live:
            while True:
                frame += 1
                live.update(render_group(build_panels(current())))
                time.sleep(max(0.1, args.interval))
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
