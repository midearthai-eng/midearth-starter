#!/usr/bin/env python3
"""Step 3 (Mega Pools): download a base model, check your fine-tuned copy, upload it.

    python examples/mega_pool_upload.py --game foodcollector --download
    python training/finetune_onnx.py --game foodcollector --base models/foodcollector/base.onnx
    python examples/mega_pool_upload.py --game foodcollector --model models/foodcollector/tuned.onnx

Uploading is free. Entering a contest pays its entry fee, so this script only
lists open contests; enter one yourself with MidEarthClient.enter_contest().
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from midearth import MidEarthClient  # noqa: E402
from check_architecture import compare  # noqa: E402

GAMES = ("foodcollector", "territorycontrol", "signal")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", choices=GAMES, required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--model", type=Path)
    args = ap.parse_args()

    base = ROOT / "models" / args.game / "base.onnx"
    if args.download:
        MidEarthClient().download_base_model(args.game, base)
        print(f"Saved {base}")
        return 0

    if not args.model:
        ap.error("--model is required unless --download is given")
    problems = compare(base, args.model)
    if problems:
        print("Not uploading: the graph differs from the base model.")
        print("\n".join(f"  - {p}" for p in problems))
        return 1

    keys = json.loads(Path(".midearth/keys.json").read_text())
    client = MidEarthClient(keys["gameplay_api_key"])
    game_id = client.game(args.game)["game_id"]
    print(json.dumps(client.upload_model(game_id, args.model), indent=2))
    print("\nOpen contests for this game:")
    for c in client.contests(game_id=game_id):
        print(f"  {c['contest_id']}  fee {c['entry_fee_usdc']} USDC  "
              f"{c['filled_slots']}/{c['max_slots']} slots  closes {c['join_deadline']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
