"""Command-line interface for optcg-deck-optimizer."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .coevolution import CoEvolutionOrchestrator
from .config import (
    DEFAULT_META_PATH,
    DEFAULT_PRESETS_PATH,
    ConstraintsConfig,
    RunConfig,
    load_meta_opponents,
    load_preset,
)
from .env import NativeRustEnv
from .legality import CardCatalog, Deck, DeckValidator
from .model import load_compact_pack, resolve_device, score_decisions_batch

REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_locked_cards(raw: str) -> dict[str, int]:
    out: dict[str, int] = {}
    if not raw.strip():
        return out
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if ":" in item:
            cid, qty_s = item.split(":", 1)
            out[cid.strip().upper()] = int(qty_s.strip())
        elif "x" in item.lower():
            qty_s, cid = item.lower().split("x", 1)
            out[cid.strip().upper()] = int(qty_s.strip())
        else:
            out[item.upper()] = 1
    return out


def _parse_banned_cards(raw: str) -> list[str]:
    return [p.strip().upper() for p in raw.split(",") if p.strip()]


def cmd_setup(args: argparse.Namespace) -> None:
    script = REPO_ROOT / "scripts" / "setup_engine.py"
    cmd = [sys.executable, str(script), "--cache-dir", args.cache_dir]
    if args.force_rebuild:
        cmd.append("--force-rebuild")
    subprocess.run(cmd, check=True)


def cmd_validate_deck(args: argparse.Namespace) -> None:
    cat = CardCatalog.from_json(Path(args.artifacts_dir) / "legality-catalog.json")
    deck = Deck.from_sim_text(Path(args.deck_file).read_text(encoding="utf-8"))
    constraints = ConstraintsConfig(
        locked_cards=_parse_locked_cards(args.locked_cards),
        banned_cards=_parse_banned_cards(args.banned_cards),
        min_2k_counters=args.min_2k_counters,
        max_non_counters=args.max_non_counters,
    )
    validator = DeckValidator(cat, constraints=constraints)
    errors = validator.validate(deck)
    if errors:
        print("INVALID:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    print(f"VALID ({deck.total_cards()} cards, {len(deck.cards)} unique)")
    print(json.dumps(cat.deck_profile(deck), indent=2))


def cmd_parity_check(args: argparse.Namespace) -> None:
    art = Path(args.artifacts_dir)
    cat = CardCatalog.from_json(art / "legality-catalog.json")
    deck = cat.default_community_deck(args.leader.upper())
    if deck is None:
        raise SystemExit(f"No community list found for leader {args.leader}")
    pack_path = art / "models" / "model-v74-ppo" / "scorer-model.json"
    ad_candidate = art / "models" / "model-v74-ppo" / f"scorer-adapter-{args.leader.lower()}.json"
    adapter_path = ad_candidate if ad_candidate.is_file() else None
    dev = resolve_device(args.device)

    with NativeRustEnv(
        art / "libopen_optcg_native.so",
        art / "mechanics-bundle.json",
        art / "compact-assets.json",
        workers=1,
    ) as env:
        env_rows = env.assets()["cardRows"]
        rust_id = env.load_scorer(pack_path, adapter_path)
        pt_model, pt_meta = load_compact_pack(
            pack_path, adapter_path, device=dev, env_card_rows=env_rows
        )
        p1_asset = deck.to_deck_asset(seed_key=deck.leader)
        for i in range(args.games):
            seed = f"cli-parity-{args.leader}-{i}"
            r_res = env.reset(
                [
                    {
                        "id": 1,
                        "p1": "cand",
                        "p1Deck": p1_asset,
                        "p2": "OP13-004#0",
                        "seed": seed,
                        "startingPlayer": "p1",
                        "record": True,
                        "frozen": {"p1": rust_id, "p2": rust_id},
                    }
                ]
            )[0]
            cur = env.reset(
                [
                    {
                        "id": 2,
                        "p1": "cand",
                        "p1Deck": p1_asset,
                        "p2": "OP13-004#0",
                        "seed": seed,
                        "startingPlayer": "p1",
                        "record": True,
                    }
                ]
            )[0]
            while not cur["done"]:
                probs_list, _ = score_decisions_batch(
                    pt_model, pt_meta, [cur], device=dev, chunk_size=1, use_amp=False
                )
                cur = env.step_fast({2: int(np.argmax(probs_list[0]))})[0]
            ra = [a["actionId"] for a in r_res["trace"]["actions"]]
            pa = [a["actionId"] for a in cur["trace"]["actions"]]
            if ra != pa or r_res["winner"] != cur["winner"]:
                raise SystemExit(
                    f"PARITY MISMATCH on game {i} ({seed}): "
                    f"rust={len(ra)}/{r_res['winner']} vs pt={len(pa)}/{cur['winner']}"
                )
            print(f"[parity] game {i + 1}/{args.games}: OK ({len(ra)} actions, winner={cur['winner']})")


def cmd_run(args: argparse.Namespace) -> None:
    preset = load_preset(args.preset, Path(args.presets_path))
    meta_opps = load_meta_opponents(Path(args.meta_config))
    constraints = ConstraintsConfig(
        locked_cards=_parse_locked_cards(args.locked_cards),
        banned_cards=_parse_banned_cards(args.banned_cards),
        min_2k_counters=args.min_2k_counters,
        max_non_counters=args.max_non_counters,
    )
    cfg = RunConfig(
        leader=args.leader.strip().upper(),
        preset=preset,
        work_dir=Path(args.work_dir).resolve(),
        artifacts_dir=Path(args.artifacts_dir).resolve(),
        meta_opponents=meta_opps,
        include_mirror=not args.no_mirror,
        mirror_weight=args.mirror_weight,
        seed=args.seed,
        workers=args.workers,
        batch_size=args.batch_size,
        device=args.device,
        constraints=constraints,
    )
    orch = CoEvolutionOrchestrator(cfg)
    summary = orch.run()
    print(json.dumps(summary, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="optcg-opt", description="OPCG AI Decklist Optimizer")
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Build/cache patched Rust engine and model-v74-ppo")
    p_setup.add_argument("--cache-dir", required=True)
    p_setup.add_argument("--force-rebuild", action="store_true")
    p_setup.set_defaults(func=cmd_setup)

    p_val = sub.add_parser("validate-deck", help="Validate a simulator-format decklist")
    p_val.add_argument("--artifacts-dir", required=True)
    p_val.add_argument("--deck-file", required=True)
    p_val.add_argument("--locked-cards", default="")
    p_val.add_argument("--banned-cards", default="")
    p_val.add_argument("--min-2k-counters", type=int, default=None)
    p_val.add_argument("--max-non-counters", type=int, default=None)
    p_val.set_defaults(func=cmd_validate_deck)

    p_par = sub.add_parser("parity-check", help="Verify PyTorch vs Rust greedy action parity")
    p_par.add_argument("--artifacts-dir", required=True)
    p_par.add_argument("--leader", default="OP18-060")
    p_par.add_argument("--games", type=int, default=2)
    p_par.add_argument("--device", default="cpu")
    p_par.set_defaults(func=cmd_parity_check)

    p_run = sub.add_parser("run", help="Run full co-evolution decklist optimization (auto-resumes)")
    p_run.add_argument("--leader", required=True, help="Standard-legal Leader card ID, e.g. OP18-060")
    p_run.add_argument("--preset", default="standard", choices=["quick", "standard", "deep"])
    p_run.add_argument("--work-dir", required=True, help="Output/checkpoint directory (Drive path in Colab)")
    p_run.add_argument("--artifacts-dir", required=True, help="Cached engine & model directory")
    p_run.add_argument("--meta-config", default=str(DEFAULT_META_PATH))
    p_run.add_argument("--presets-path", default=str(DEFAULT_PRESETS_PATH))
    p_run.add_argument("--no-mirror", action="store_true")
    p_run.add_argument("--mirror-weight", type=float, default=0.12)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--workers", type=int, default=0)
    p_run.add_argument("--batch-size", type=int, default=256)
    p_run.add_argument("--device", default="auto")
    p_run.add_argument("--locked-cards", default="", help="Comma-separated e.g. OP18-093:5,OP18-064:4")
    p_run.add_argument("--banned-cards", default="", help="Comma-separated e.g. OP05-077")
    p_run.add_argument("--min-2k-counters", type=int, default=None)
    p_run.add_argument("--max-non-counters", type=int, default=None)
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
