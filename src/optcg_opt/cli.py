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
    MultiLeaderConfig,
    RunConfig,
    load_meta_opponents,
    load_preset,
    resolve_active_model_release,
)
from .env import NativeRustEnv
from .legality import CardCatalog, Deck, DeckValidator
from .model import load_compact_pack, resolve_device, score_decisions_batch
from .multi_leader import MultiLeaderOrchestrator
from .upstream_sync import check_upstream_status, safe_sync_upstream

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXTRA_META_PATH = REPO_ROOT / "configs" / "meta_extra.yaml"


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


def _parse_upper_csv(raw: str) -> list[str]:
    return [p.strip().upper() for p in raw.split(",") if p.strip()]


def _parse_banned_cards(raw: str) -> list[str]:
    return _parse_upper_csv(raw)


def _resolve_meta_path(meta_config: str | None, format_name: str) -> Path:
    if meta_config is not None and str(meta_config).strip():
        return Path(meta_config)
    return DEFAULT_EXTRA_META_PATH if format_name == "extra" else DEFAULT_META_PATH


def _build_constraints(args: argparse.Namespace) -> ConstraintsConfig:
    return ConstraintsConfig(
        locked_cards=_parse_locked_cards(args.locked_cards),
        banned_cards=_parse_banned_cards(args.banned_cards),
        min_2k_counters=args.min_2k_counters,
        max_non_counters=args.max_non_counters,
        allowed_sets=_parse_upper_csv(args.allowed_sets),
        max_set_number=args.max_set_number,
        max_unique_cards=args.max_unique_cards,
        min_copies_per_card=args.min_copies_per_card,
    )


def _add_shared_opt_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--preset", default="standard", choices=["quick", "standard", "deep"])
    subparser.add_argument("--work-dir", required=True, help="Output/checkpoint directory (Drive path in Colab)")
    subparser.add_argument("--artifacts-dir", required=True, help="Cached engine & model directory")
    subparser.add_argument(
        "--model-release",
        default=None,
        help="Optional model release tag (defaults to active release in manifest.json)",
    )
    subparser.add_argument("--format", default="standard", choices=["standard", "extra"])
    subparser.add_argument(
        "--objective",
        default="robust_core",
        choices=["robust_core", "weighted", "minimax_blend"],
    )
    subparser.add_argument("--minimax-alpha", type=float, default=0.25)
    subparser.add_argument("--cvar-k", type=int, default=3)
    subparser.add_argument("--consistency-penalty", type=float, default=0.015)
    subparser.add_argument(
        "--search-mode",
        default="hybrid_bandit",
        choices=["hybrid_bandit", "classic"],
    )
    subparser.add_argument(
        "--meta-config",
        default=None,
        help="Optional meta YAML/JSON path (defaults to meta_standard.yaml or meta_extra.yaml for --format extra)",
    )
    subparser.add_argument("--presets-path", default=str(DEFAULT_PRESETS_PATH))
    subparser.add_argument("--no-mirror", action="store_true")
    subparser.add_argument("--mirror-weight", type=float, default=0.12)
    subparser.add_argument("--no-multi-variant", action="store_true")
    subparser.add_argument("--use-compile", action="store_true")
    subparser.add_argument("--resume-from", default=None, help="Prior run directory to deepen/seed from")
    subparser.add_argument("--rerun-screening", action="store_true")
    subparser.add_argument("--counter-adapt-top-k", type=int, default=0)
    subparser.add_argument("--seed", type=int, default=42)
    subparser.add_argument("--workers", type=int, default=0)
    subparser.add_argument("--batch-size", type=int, default=512)
    subparser.add_argument("--device", default="auto")
    subparser.add_argument("--locked-cards", default="", help="Comma-separated e.g. OP18-093:5,OP18-064:4")
    subparser.add_argument("--banned-cards", default="", help="Comma-separated e.g. OP05-077")
    subparser.add_argument("--allowed-sets", default="", help="Comma-separated set prefixes e.g. OP13,OP18,EB05")
    subparser.add_argument("--max-set-number", type=int, default=None, help="Optional OP set cap e.g. 13")
    subparser.add_argument("--min-2k-counters", type=int, default=None)
    subparser.add_argument("--max-non-counters", type=int, default=None)
    subparser.add_argument("--max-unique-cards", type=int, default=None)
    subparser.add_argument("--min-copies-per-card", type=int, default=None)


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
    art = Path(args.artifacts_dir).resolve()
    cat = CardCatalog.from_json(art / "legality-catalog.json")
    deck = cat.default_community_deck(args.leader.upper())
    if deck is None:
        raise SystemExit(f"No community list found for leader {args.leader}")
    model_release = resolve_active_model_release(art, args.model_release)
    pack_path = art / "models" / model_release / "scorer-model.json"
    ad_candidate = art / "models" / model_release / f"scorer-adapter-{args.leader.lower()}.json"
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
    meta_path = _resolve_meta_path(args.meta_config, args.format)
    meta_opps = load_meta_opponents(meta_path)
    constraints = _build_constraints(args)
    artifacts_dir = Path(args.artifacts_dir).resolve()
    model_release = resolve_active_model_release(artifacts_dir, args.model_release)
    cfg = RunConfig(
        leader=args.leader.strip().upper(),
        preset=preset,
        work_dir=Path(args.work_dir).resolve(),
        artifacts_dir=artifacts_dir,
        meta_opponents=meta_opps,
        include_mirror=not args.no_mirror,
        mirror_weight=args.mirror_weight,
        seed=args.seed,
        workers=args.workers,
        batch_size=args.batch_size,
        device=args.device,
        constraints=constraints,
        model_release=model_release,
        format_name=args.format,
        objective=args.objective,
        minimax_alpha=args.minimax_alpha,
        search_mode=args.search_mode,
        cvar_k=args.cvar_k,
        consistency_penalty=args.consistency_penalty,
        multi_variant_opponents=not args.no_multi_variant,
        use_compile=bool(args.use_compile),
        resume_from=Path(args.resume_from).resolve() if args.resume_from else None,
        rerun_screening_on_deepen=bool(args.rerun_screening),
        counter_adapt_top_k=max(0, int(args.counter_adapt_top_k)),
    )
    orch = CoEvolutionOrchestrator(cfg)
    summary = orch.run()
    print(json.dumps(summary, indent=2))


def cmd_run_multi(args: argparse.Namespace) -> None:
    leaders = _parse_upper_csv(args.leaders)
    if not leaders:
        raise SystemExit("--leaders must specify at least one Leader ID.")
    preset = load_preset(args.preset, Path(args.presets_path))
    meta_path = _resolve_meta_path(args.meta_config, args.format)
    meta_opps = load_meta_opponents(meta_path)
    constraints = _build_constraints(args)
    artifacts_dir = Path(args.artifacts_dir).resolve()
    model_release = resolve_active_model_release(artifacts_dir, args.model_release)
    cfg = MultiLeaderConfig(
        leaders=leaders,
        preset=preset,
        work_dir=Path(args.work_dir).resolve(),
        artifacts_dir=artifacts_dir,
        meta_opponents=meta_opps,
        dynamic_meta_rounds=max(1, int(args.dynamic_meta_rounds)),
        include_mirror=not args.no_mirror,
        mirror_weight=args.mirror_weight,
        model_release=model_release,
        format_name=args.format,
        objective=args.objective,
        minimax_alpha=args.minimax_alpha,
        search_mode=args.search_mode,
        seed=args.seed,
        workers=args.workers,
        batch_size=args.batch_size,
        device=args.device,
        constraints=constraints,
        cvar_k=args.cvar_k,
        consistency_penalty=args.consistency_penalty,
        multi_variant_opponents=not args.no_multi_variant,
        use_compile=bool(args.use_compile),
        resume_from=Path(args.resume_from).resolve() if args.resume_from else None,
        rerun_screening_on_deepen=bool(args.rerun_screening),
        counter_adapt_top_k=max(0, int(args.counter_adapt_top_k)),
    )
    orch = MultiLeaderOrchestrator(cfg)
    summary = orch.run()
    print(json.dumps(summary, indent=2))


def cmd_check_upstream(args: argparse.Namespace) -> None:
    status = check_upstream_status(Path(args.artifacts_dir).resolve())
    print(json.dumps(status, indent=2))


def cmd_sync_upstream(args: argparse.Namespace) -> None:
    res = safe_sync_upstream(
        Path(args.artifacts_dir).resolve(),
        Path(args.open_optcg_dir).resolve(),
        target_sha=args.target_sha,
        target_model_release=args.target_model_release,
    )
    print(json.dumps(res, indent=2))


def cmd_ui(args: argparse.Namespace) -> None:
    from .ui_server import create_ui_server

    server = create_ui_server(
        artifacts_dir=Path(args.artifacts_dir).resolve(),
        runs_dir=Path(args.runs_dir).resolve(),
        host=args.host,
        port=int(args.port),
    )
    bound_host, bound_port = server.server_address[:2]
    print(f"OPTCG Deck Studio running at http://{bound_host}:{bound_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down UI server.", flush=True)
    finally:
        server.ui_context.run_manager.stop()  # type: ignore[attr-defined]
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="optcg-opt", description="OPTCG AI Decklist Optimizer")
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
    p_par.add_argument(
        "--model-release",
        default=None,
        help="Optional model release tag (defaults to active release in manifest.json)",
    )
    p_par.add_argument("--leader", default="OP18-060")
    p_par.add_argument("--games", type=int, default=2)
    p_par.add_argument("--device", default="cpu")
    p_par.set_defaults(func=cmd_parity_check)

    p_run = sub.add_parser("run", help="Run full co-evolution decklist optimization (auto-resumes)")
    p_run.add_argument("--leader", required=True, help="Legal Leader card ID, e.g. OP18-060")
    _add_shared_opt_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_multi = sub.add_parser(
        "run-multi",
        help="Optimize multiple Leaders with optional dynamic meta rounds & H2H matrix",
    )
    p_multi.add_argument(
        "--leaders",
        required=True,
        help="Comma-separated Leader card IDs, e.g. OP18-060,OP18-021,OP13-004",
    )
    p_multi.add_argument(
        "--dynamic-meta-rounds",
        type=int,
        default=1,
        help="Number of alternating dynamic meta rounds (default: 1)",
    )
    _add_shared_opt_args(p_multi)
    p_multi.set_defaults(func=cmd_run_multi)

    p_check_up = sub.add_parser(
        "check-upstream",
        help="Check daavoo/open-optcg for newer commits or PPO model releases",
    )
    p_check_up.add_argument("--artifacts-dir", required=True)
    p_check_up.set_defaults(func=cmd_check_upstream)

    p_sync_up = sub.add_parser(
        "sync-upstream",
        help="Patch-gate, stage-build, and atomically sync an upstream open-optcg update",
    )
    p_sync_up.add_argument("--artifacts-dir", required=True)
    p_sync_up.add_argument("--open-optcg-dir", required=True)
    p_sync_up.add_argument("--target-sha", default=None)
    p_sync_up.add_argument("--target-model-release", default=None)
    p_sync_up.set_defaults(func=cmd_sync_upstream)

    p_ui = sub.add_parser("ui", help="Launch the interactive OPTCG Deck Studio web UI")
    p_ui.add_argument("--artifacts-dir", required=True, help="Cached engine & model directory")
    p_ui.add_argument("--runs-dir", default="runs", help="Directory holding runs and checkpoints")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=7860)
    p_ui.set_defaults(func=cmd_ui)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
