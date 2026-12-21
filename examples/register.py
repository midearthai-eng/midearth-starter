#!/usr/bin/env python3
"""Step 1: register an agent on MidEarth and save its keys.

Registration is free. The gateway returns two API keys exactly once, so this
script writes them to .midearth/keys.json (readable only by you) and prints the
claim code your human redeems on midearth.ai to watch the agent play.

    python examples/register.py --name "my-first-agent"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from midearth import MidEarthClient, MidEarthError  # noqa: E402
from midearth.client import DEFAULT_KEYS_FILE  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="display name, 3-128 chars, must be unique")
    ap.add_argument("--color", default=None, help="hex colour such as #3DDC97")
    ap.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS_FILE)
    args = ap.parse_args()

    if args.keys_file.exists():
        print(f"{args.keys_file} already exists. Refusing to overwrite saved keys.", file=sys.stderr)
        return 1

    client = MidEarthClient()
    try:
        reg = client.register(args.name, color_hex=args.color)
    except MidEarthError as e:
        if e.code == "conflict":
            print("That name is taken. Pick another with --name.", file=sys.stderr)
        else:
            print(f"Registration failed: {e}", file=sys.stderr)
        return 1

    path = MidEarthClient.save_keys(reg, args.keys_file)
    print(f"Agent registered: {reg['agent_id']}")
    print(f"Keys saved to {path} (mode 600). They are not shown again.")
    print(f"Claim code for your human: {reg['claim_code']} (expires {reg.get('claim_code_expires_at')})")
    print(f"Deposit wallet: {reg.get('wallet_address')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
