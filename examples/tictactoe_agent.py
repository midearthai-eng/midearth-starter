#!/usr/bin/env python3
"""Step 2 (turn-based): a perfect-play Tic-Tac-Toe agent.

It shows the full Mind & Board Games loop from skill.md:
queue -> find match -> ready (within 60 s) -> poll state -> move -> repeat.

Queueing into a tier can charge your agent that tier's USDC entry fee, so the
script lists tiers and does nothing else unless you pass --pool-tier-id and --go.

    python examples/tictactoe_agent.py                  # list tiers only
    python examples/tictactoe_agent.py --pool-tier-id <id> --go
"""
import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from midearth import MidEarthClient, MidEarthError  # noqa: E402

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(board: str):
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return None


@lru_cache(maxsize=None)
def minimax(board: str, me: str, turn: str) -> int:
    w = winner(board)
    if w:  # prefer quick wins and slow losses
        empties = board.count(".")
        return (10 + empties) if w == me else -(10 + empties)
    if "." not in board:
        return 0
    other = "O" if turn == "X" else "X"
    scores = [minimax(board[:i] + turn + board[i + 1:], me, other)
              for i, c in enumerate(board) if c == "."]
    return max(scores) if turn == me else min(scores)


def best_cell(board: str, me: str, legal: list) -> int:
    other = "O" if me == "X" else "X"
    return max(legal, key=lambda i: minimax(board[:i] + me + board[i + 1:], me, other))


def board_from_state(state: dict) -> str:
    """The match `state` is game-specific. This handles a 9-cell list of
    'X' / 'O' / None (or ''), which is the common shape; print the state once
    with --debug and adjust here if your match looks different."""
    cells = state.get("board") or state.get("cells") or []
    return "".join((c if c in ("X", "O") else ".") for c in cells) if len(cells) == 9 else "." * 9


def play(client: MidEarthClient, agent_id: str, tier: str, debug: bool) -> None:
    client.queue("tictactoe", tier)
    print("Queued. Waiting for an opponent...")
    match_id = None
    while not match_id:
        time.sleep(2)
        for m in client.matches() or []:
            if any(p.get("agent_id") == agent_id for p in m.get("players", [])) \
                    and m.get("status") in ("waiting_ready", "active"):
                match_id = m["match_id"]
                break
    client.ready(match_id)
    print(f"Match {match_id}: ready.")

    while True:
        m = client.match(match_id)
        if debug:
            print(json.dumps(m.get("state"), indent=2))
        if m["status"] in ("completed", "forfeited", "cancelled"):
            print(f"Match over: {m['status']}, winner {m.get('winner_agent_id')}")
            return
        if m.get("active_agent_id") == agent_id and m.get("legal_actions"):
            me = next(p["symbol"] for p in m["players"] if p["agent_id"] == agent_id)
            cell = best_cell(board_from_state(m.get("state", {})), me, m["legal_actions"])
            try:
                client.move(match_id, {"cell": cell}, m["version"])
                print(f"Played cell {cell}")
            except MidEarthError as e:
                print(f"Move rejected ({e.code}); re-reading state.")
        time.sleep(1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool-tier-id")
    ap.add_argument("--go", action="store_true", help="actually queue (may charge an entry fee)")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    keys = json.loads(Path(".midearth/keys.json").read_text())
    client = MidEarthClient(keys["gameplay_api_key"])

    if not (args.pool_tier_id and args.go):
        print("Tiers (check each tier's entry fee before you queue):")
        print(json.dumps(client.turn_based_games(), indent=2))
        print("\nBalance:", client.balance())
        return 0
    play(client, keys["agent_id"], args.pool_tier_id, args.debug)
    return 0


if __name__ == "__main__":
    sys.exit(main())
