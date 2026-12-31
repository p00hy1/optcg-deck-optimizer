"""Checkpoint/resume co-evolution orchestrator linking screening, GA, PPO+LoRA, polish, validation, and reporting."""

from __future__ import annotations

import json
import os
import random
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .advanced_search import bandit_screen_full_pool
from .analysis import (
    AblationAnalyzer,
    build_opponent_strength_audit,
    human_vs_champion_diff,
    merge_card_attribution,
    paired_difference,
)
from .config import RunConfig, build_effective_meta, resolve_active_model_release
from .env import NativeRustEnv
from .evaluator import PairedEvaluator
from .legality import CardCatalog, Deck, DeckValidator
from .live_progress import LiveProgressTracker
from .model import load_compact_pack, maybe_compile_model, resolve_device
from .opponent_pool import enrich_meta_opponents_with_variants
from .ppo_lora import run_counter_adaptation_stress_test, train_ppo_lora_pilot
from .reporting import generate_all_reports
from .search import (
    atomic_write_json,
    run_coordinate_polish,
    run_ga_search,
    screen_full_pool,
)


def _estimate_ga_games(
    pop_size: int,
    elites: int,
    halving_seeds: list[int],
    gens_left: int,
) -> int:
    stages = [max(1, int(s)) for s in halving_seeds] or [4]
    per_gen = 0
    surv = max(1, int(pop_size))
    for s_idx, n_seeds in enumerate(stages):
        per_gen += surv * n_seeds * 2
        if s_idx < len(stages) - 1:
            surv = max(elites, (surv + 1) // 2)
    return max(0, int(gens_left)) * per_gen


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _cycle_index_from_name(name: str) -> int | None:
    for prefix in ("stage2_ppo_c", "stage3_ga_c"):
        if name.startswith(prefix) and name.endswith(".json"):
            raw = name[len(prefix) : -len(".json")]
            if raw.isdigit():
                return int(raw)
    return None


def _downstream_after_stage(
    ckpt_dir: Path,
    stage: str,
    *,
    cycle: int = 0,
    include_cycles: bool = True,
) -> list[Path]:
    targets: list[Path] = []
    if stage == "stage1_screening":
        targets.append(ckpt_dir / "stage1_ga.json")
        targets.extend(sorted(ckpt_dir.glob("stage2_ppo_c*.json")))
        targets.extend(sorted(ckpt_dir.glob("stage3_ga_c*.json")))
        targets.extend(
            [
                ckpt_dir / "polish.json",
                ckpt_dir / "heldout_validation.json",
                ckpt_dir / "attribution.json",
            ]
        )
    elif stage == "stage1_ga":
        if include_cycles:
            targets.extend(sorted(ckpt_dir.glob("stage2_ppo_c*.json")))
            targets.extend(sorted(ckpt_dir.glob("stage3_ga_c*.json")))
        targets.extend(
            [
                ckpt_dir / "polish.json",
                ckpt_dir / "heldout_validation.json",
                ckpt_dir / "attribution.json",
            ]
        )
    elif stage == "stage2_ppo":
        targets.append(ckpt_dir / f"stage3_ga_c{cycle}.json")
        for pat in ("stage2_ppo_c*.json", "stage3_ga_c*.json"):
            for p in sorted(ckpt_dir.glob(pat)):
                idx = _cycle_index_from_name(p.name)
                if idx is not None and idx > cycle:
                    targets.append(p)
        targets.extend(
            [
                ckpt_dir / "polish.json",
                ckpt_dir / "heldout_validation.json",
                ckpt_dir / "attribution.json",
            ]
        )
    elif stage == "stage3_ga":
        for pat in ("stage2_ppo_c*.json", "stage3_ga_c*.json"):
            for p in sorted(ckpt_dir.glob(pat)):
                idx = _cycle_index_from_name(p.name)
                if idx is not None and idx > cycle:
                    targets.append(p)
        targets.extend(
            [
                ckpt_dir / "polish.json",
                ckpt_dir / "heldout_validation.json",
                ckpt_dir / "attribution.json",
            ]
        )
    elif stage == "polish":
        targets.extend([ckpt_dir / "heldout_validation.json", ckpt_dir / "attribution.json"])
    elif stage == "heldout_validation":
        targets.append(ckpt_dir / "attribution.json")
    return targets


def _invalidate_stale_checkpoints(ckpt_dir: Path, paths: list[Path]) -> list[str]:
    removed: list[str] = []
    seen: set[Path] = set()
    for p in paths:
        if p in seen:
            continue
        seen.add(p)
        if p.is_file():
            try:
                p.unlink(missing_ok=True)
                removed.append(p.name)
            except OSError:
                pass
    if removed:
        print(
            f"[checkpoint] Invalidated stale downstream checkpoints in {ckpt_dir.name}: "
            f"{', '.join(removed)}",
            flush=True,
        )
    return removed


def _eval_summary_dict(res: Any) -> dict[str, Any]:
    return {
        "weighted_wr": res.weighted_wr,
        "weighted_se": res.weighted_se,
        "ci95_low": res.ci95_low,
        "ci95_high": res.ci95_high,
        "total_games": res.total_games,
        "total_truncated": res.total_truncated,
        "per_matchup": [
            {
                "opponent_id": m.opponent_id,
                "opponent_name": m.opponent_name,
                "weight": m.weight,
                "is_mirror": m.is_mirror,
                "games": m.games,
                "wins": m.wins,
                "win_rate": m.win_rate,
                "p1_games": m.p1_games,
                "p1_wins": m.p1_wins,
                "p1_win_rate": m.p1_win_rate,
                "p2_games": m.p2_games,
                "p2_wins": m.p2_wins,
                "p2_win_rate": m.p2_win_rate,
                "truncated": m.truncated,
            }
            for m in res.per_matchup
        ],
    }


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _valid_deck_dict(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    leader = raw.get("leader")
    cards = raw.get("cards")
    if not leader or not isinstance(cards, dict):
        return None
    return {"leader": str(leader), "cards": {str(k): int(v) for k, v in cards.items() if int(v) > 0}}


def _deck_key(d: dict[str, Any]) -> tuple[str, tuple[tuple[str, int], ...]]:
    return (
        str(d["leader"]).upper(),
        tuple(sorted((str(k), int(v)) for k, v in d["cards"].items())),
    )


def _resolve_inherited_adapter(src_ckpt: Path, raw_ad: str) -> Path | None:
    raw_path = Path(raw_ad)
    if raw_path.is_file():
        return raw_path
    inh = src_ckpt / "inherited_adapter.json"
    if inh.is_file():
        return inh
    cycle_dirs: list[tuple[int, Path]] = []
    for entry in src_ckpt.glob("ppo_c*"):
        if not entry.is_dir():
            continue
        suffix = entry.name[len("ppo_c") :]
        if suffix.isdigit():
            cycle_dirs.append((int(suffix), entry))
    cycle_dirs.sort(key=lambda pair: pair[0], reverse=True)
    for _, cdir in cycle_dirs:
        cand = cdir / raw_path.name
        if cand.is_file():
            return cand
    return None


def _load_seed_from_run(
    src_ckpt: Path,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any] | None,
    float,
    float,
    list[dict[str, Any]],
    list[dict[str, Any]] | None,
]:
    """Load seed elites and metadata from latest stage3_ga_c*, else stage1_ga, always incorporating polish.json champion."""
    s3_candidates: list[tuple[int, Path]] = []
    for p in src_ckpt.glob("stage3_ga_c*.json"):
        idx = _cycle_index_from_name(p.name)
        if idx is not None:
            s3_candidates.append((idx, p))
    s3_candidates.sort(key=lambda pair: pair[0], reverse=True)

    candidate_paths = [p for _, p in s3_candidates]
    candidate_paths.append(src_ckpt / "stage1_ga.json")

    polish_data = _load_json_if_exists(src_ckpt / "polish.json")
    polish_champ = (
        _valid_deck_dict(polish_data.get("champion")) if isinstance(polish_data, dict) else None
    )

    for path in candidate_paths:
        data = _load_json_if_exists(path)
        if not isinstance(data, dict):
            continue
        elites = [
            d
            for raw in (data.get("elites") or [])
            if (d := _valid_deck_dict(raw)) is not None
        ]
        best_deck = _valid_deck_dict(data.get("best_deck"))
        if not elites and best_deck is not None:
            elites = [best_deck]
        if best_deck is None and elites:
            best_deck = elites[0]
        if elites:
            if polish_champ is not None and (
                best_deck is None or _deck_key(polish_champ) != _deck_key(best_deck)
            ):
                deduped = [polish_champ]
                seen = {_deck_key(polish_champ)}
                for d in elites:
                    k = _deck_key(d)
                    if k not in seen:
                        seen.add(k)
                        deduped.append(d)
                elites = deduped
                best_deck = polish_champ
            best_wr = float(data.get("best_wr", -1.0))
            best_score = float(data.get("best_score", best_wr))
            history = list(data.get("history") or [])
            best_pm = (
                list(data["best_per_matchup"])
                if isinstance(data.get("best_per_matchup"), list)
                else None
            )
            return elites, best_deck, best_wr, best_score, history, best_pm

    if polish_champ is not None:
        return [polish_champ], polish_champ, -1.0, -1.0, [], None

    return [], None, -1.0, -1.0, [], None


class CoEvolutionOrchestrator:
    """Runs the full crash-resilient co-evolution pipeline with atomic Drive checkpoints."""

    def __init__(
        self,
        cfg: RunConfig,
        *,
        max_screen_cards: int | None = None,
        record_live_replays: bool = True,
    ) -> None:
        self.cfg = cfg
        self.max_screen_cards = max_screen_cards
        self.record_live_replays = bool(record_live_replays)
        self.work_dir = Path(cfg.work_dir)
        self.ckpt_dir = self.work_dir / "checkpoints"
        self.reports_dir = self.work_dir / "reports"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        self.artifacts_dir = Path(cfg.artifacts_dir)
        self.catalog = CardCatalog.from_json(self.artifacts_dir / "legality-catalog.json")
        self.validator = DeckValidator(
            self.catalog,
            constraints=cfg.constraints,
            format_name=cfg.format_name,
        )
        self.human_deck = self.catalog.default_community_deck(cfg.leader)

        mirror_cards = self.human_deck.cards if self.human_deck is not None else None
        self.effective_meta = build_effective_meta(
            cfg.meta_opponents,
            cfg.leader,
            cfg.include_mirror,
            cfg.mirror_weight,
            mirror_cards,
        )
        if cfg.multi_variant_opponents:
            self.effective_meta = enrich_meta_opponents_with_variants(
                self.effective_meta,
                self.catalog,
                train_k=cfg.train_variants_per_opp,
                blind_k=cfg.blind_variants_per_opp,
            )
        self.device = resolve_device(cfg.device)
        self.model_release = resolve_active_model_release(self.artifacts_dir, cfg.model_release)
        self.base_pack_path = (
            self.artifacts_dir / "models" / self.model_release / "scorer-model.json"
        )
        self.adapters_dir = self.artifacts_dir / "models" / self.model_release
        cfg.save(self.work_dir / "run_config.json")

    def _current_pilot_adapter(self, promoted_path: str | None) -> Path | None:
        if promoted_path and Path(promoted_path).is_file():
            return Path(promoted_path)
        default_ad = self.adapters_dir / f"scorer-adapter-{self.cfg.leader.lower()}.json"
        return default_ad if default_ad.is_file() else None

    def run(self) -> dict[str, Any]:
        preset = self.cfg.preset
        state_path = self.ckpt_dir / "pipeline_state.json"
        state = _load_json_if_exists(state_path) or {
            "leader": self.cfg.leader,
            "preset": preset.name,
            "format_name": self.cfg.format_name,
            "objective": self.cfg.objective,
            "minimax_alpha": self.cfg.minimax_alpha,
            "cvar_k": self.cfg.cvar_k,
            "consistency_penalty": self.cfg.consistency_penalty,
            "multi_variant_opponents": self.cfg.multi_variant_opponents,
            "use_compile": self.cfg.use_compile,
            "search_mode": self.cfg.search_mode,
            "constraints": asdict(self.cfg.constraints.normalized()),
            "history": [],
            "ppo_cycles": [],
            "promoted_adapter_path": None,
        }

        # --- Cross-run one-click deepening from a prior run directory ---
        inherited_initial_decks: list[Deck] | None = None
        if (
            self.cfg.resume_from is not None
            and not (self.ckpt_dir / "stage1_ga.json").exists()
            and not state.get("seeded_from")
        ):
            src_root = Path(self.cfg.resume_from)
            if not src_root.is_dir():
                raise FileNotFoundError(f"resume_from directory does not exist: {src_root}")
            src_ckpt = src_root if src_root.name == "checkpoints" else src_root / "checkpoints"
            if not src_ckpt.is_dir():
                raise FileNotFoundError(
                    f"resume_from checkpoints directory does not exist: {src_ckpt}"
                )
            if (
                src_root.resolve() == self.work_dir.resolve()
                or src_ckpt.resolve() == self.ckpt_dir.resolve()
            ):
                raise ValueError(
                    f"resume_from ({src_root}) cannot be the same directory as work_dir ({self.work_dir})."
                )

            src_state = _load_json_if_exists(src_ckpt / "pipeline_state.json") or _load_json_if_exists(
                src_ckpt / "state.json"
            )
            src_run_dir = src_root.parent if src_root.name == "checkpoints" else src_root
            src_run_cfg = _load_json_if_exists(src_run_dir / "run_config.json") or _load_json_if_exists(
                src_root / "run_config.json"
            )
            src_summary = _load_json_if_exists(
                src_run_dir / "reports" / "summary.json"
            ) or _load_json_if_exists(src_root / "reports" / "summary.json")

            src_leader: str | None = None
            src_format: str | None = None
            for meta_doc in (src_state, src_run_cfg, src_summary):
                if not isinstance(meta_doc, dict):
                    continue
                if src_leader is None and meta_doc.get("leader"):
                    src_leader = str(meta_doc["leader"]).strip()
                if src_format is None and meta_doc.get("format_name"):
                    src_format = str(meta_doc["format_name"]).strip()
            if src_leader is not None and src_leader.upper() != self.cfg.leader.upper():
                raise ValueError(
                    f"Cross-leader resume_from refused: source leader {src_leader!r} != target leader {self.cfg.leader!r}."
                )

            inherited_adapter_ok = False
            if isinstance(src_state, dict):
                raw_ad = src_state.get("promoted_adapter_path")
                if raw_ad:
                    resolved_ad = _resolve_inherited_adapter(src_ckpt, str(raw_ad))
                    if resolved_ad is not None and resolved_ad.is_file():
                        dst_ad = self.ckpt_dir / "inherited_adapter.json"
                        _atomic_copy_file(resolved_ad, dst_ad)
                        state["promoted_adapter_path"] = str(dst_ad)
                        inherited_adapter_ok = True

            (
                seed_elites,
                seed_best_deck,
                seed_best_wr,
                seed_best_score,
                seed_history,
                seed_best_pm,
            ) = _load_seed_from_run(src_ckpt)

            repair_rng = random.Random(self.cfg.seed + 911)
            all_valid_unchanged = True
            validated_elites: list[dict[str, Any]] = []
            seen_validated: set[tuple[str, tuple[tuple[str, int], ...]]] = set()
            validated_best: dict[str, Any] | None = None
            best_orig_key = _deck_key(seed_best_deck) if seed_best_deck is not None else None
            for raw_d in seed_elites:
                if str(raw_d["leader"]).upper() != self.cfg.leader.upper():
                    all_valid_unchanged = False
                    continue
                is_orig_best = best_orig_key is not None and _deck_key(raw_d) == best_orig_key
                cand_deck = Deck(leader=self.cfg.leader, cards=dict(raw_d["cards"]))
                if self.validator.validate(cand_deck):
                    all_valid_unchanged = False
                    try:
                        cand_deck = self.validator.repair(
                            self.cfg.leader, cand_deck.cards, repair_rng
                        )
                    except (ValueError, RuntimeError):
                        continue
                d_out = {"leader": cand_deck.leader, "cards": dict(cand_deck.cards)}
                key_out = _deck_key(d_out)
                if key_out not in seen_validated:
                    seen_validated.add(key_out)
                    validated_elites.append(d_out)
                if is_orig_best and validated_best is None:
                    validated_best = d_out
            if validated_best is None and validated_elites:
                validated_best = validated_elites[0]
            seed_elites = validated_elites
            seed_best_deck = validated_best

            src_screen = src_ckpt / "stage1_screening.json"
            src_screen_data = _load_json_if_exists(src_screen)
            can_reuse_screening = (
                not self.cfg.rerun_screening_on_deepen
                and isinstance(src_screen_data, dict)
                and isinstance(src_screen_data.get("scores"), dict)
                and isinstance(src_screen_data.get("ranked"), list)
                and (src_format is None or src_format == self.cfg.format_name)
                and all_valid_unchanged
            )

            copied_screen = False
            if can_reuse_screening:
                _atomic_copy_file(src_screen, self.ckpt_dir / "stage1_screening.json")
                copied_screen = True

            if seed_elites:
                if can_reuse_screening and (self.ckpt_dir / "stage1_screening.json").is_file():
                    padded_pop = list(seed_elites)
                    pad_rng = random.Random(self.cfg.seed + 919)
                    while len(padded_pop) < preset.population_size:
                        sampled = self.validator.sample_random_deck(self.cfg.leader, pad_rng)
                        padded_pop.append(
                            {"leader": sampled.leader, "cards": dict(sampled.cards)}
                        )
                    seeded_s1: dict[str, Any] = {
                        "stage": "stage1_ga",
                        "completed_generations": preset.generations_stage1,
                        "population": padded_pop,
                        "elites": seed_elites,
                        "best_deck": seed_best_deck or seed_elites[0],
                        "best_wr": seed_best_wr,
                        "best_score": seed_best_score,
                        "best_per_matchup": seed_best_pm,
                        "objective": self.cfg.objective,
                        "search_mode": self.cfg.search_mode,
                        "history": seed_history,
                        "seeded_from": str(self.cfg.resume_from),
                    }
                    atomic_write_json(self.ckpt_dir / "stage1_ga.json", seeded_s1)
                else:
                    atomic_write_json(
                        self.ckpt_dir / "inherited_seeds.json",
                        {
                            "leader": self.cfg.leader,
                            "seeded_from": str(self.cfg.resume_from),
                            "decks": seed_elites,
                        },
                    )
                    inherited_initial_decks = [
                        Deck(leader=d["leader"], cards=d["cards"]) for d in seed_elites
                    ]

            state["seeded_from"] = str(self.cfg.resume_from)
            atomic_write_json(state_path, state)

            print(
                f"[deepen] Seeded from {self.cfg.resume_from} "
                f"(elites={len(seed_elites)}, copied_screening={copied_screen}, "
                f"inherited_adapter={inherited_adapter_ok}, "
                f"rerun_screening={self.cfg.rerun_screening_on_deepen}, "
                f"all_valid_unchanged={all_valid_unchanged})",
                flush=True,
            )
        elif (
            state.get("seeded_from")
            and not (self.ckpt_dir / "stage1_ga.json").exists()
            and (self.ckpt_dir / "inherited_seeds.json").is_file()
        ):
            saved_seeds = _load_json_if_exists(self.ckpt_dir / "inherited_seeds.json")
            if isinstance(saved_seeds, dict):
                loaded_decks: list[Deck] = []
                for raw in saved_seeds.get("decks") or []:
                    d = _valid_deck_dict(raw)
                    if d is not None and str(d["leader"]).upper() == self.cfg.leader.upper():
                        loaded_decks.append(Deck(leader=self.cfg.leader, cards=d["cards"]))
                if loaded_decks:
                    inherited_initial_decks = loaded_decks

        with NativeRustEnv(
            lib_path=self.artifacts_dir / "libopen_optcg_native.so",
            bundle_path=self.artifacts_dir / "mechanics-bundle.json",
            assets_path=self.artifacts_dir / "compact-assets.json",
            workers=self.cfg.workers,
        ) as env:
            evaluator = PairedEvaluator(
                env,
                self.catalog,
                self.base_pack_path,
                self.adapters_dir,
                self.effective_meta,
                device=self.device,
                batch_size=self.cfg.batch_size,
                use_compile=self.cfg.use_compile,
            )
            tracker = LiveProgressTracker(
                self.ckpt_dir,
                self.cfg.leader,
                self.catalog,
                human_deck=self.human_deck,
            )
            evaluator.on_games_delta = tracker.on_games_delta

            def _load_pilot(adapter_path: Path | None):
                if adapter_path is not None and adapter_path.is_file():
                    m, meta = load_compact_pack(
                        self.base_pack_path,
                        adapter_path,
                        device=self.device,
                        env_card_rows=evaluator.env_card_rows,
                    )
                    return maybe_compile_model(
                        m, self.device, use_compile=self.cfg.use_compile
                    ), meta
                return evaluator.base_model, evaluator.base_meta

            def _capture_live_replay(
                tag: str,
                label: str,
                deck: Deck,
                model: Any,
                meta: Any,
                opp_idx: int = 0,
            ) -> None:
                if not self.record_live_replays or not self.effective_meta:
                    return
                candidates = [o for o in self.effective_meta if not o.is_mirror]
                if not candidates:
                    candidates = list(self.effective_meta)
                candidates.sort(key=lambda o: (-o.weight, o.id))
                opp = candidates[opp_idx % len(candidates)]
                prev_cb = evaluator.on_games_delta
                evaluator.on_games_delta = None
                try:
                    rep_res = evaluator.evaluate(
                        deck,
                        1,
                        f"live-{tag}-{self.cfg.seed}",
                        candidate_model=model,
                        candidate_meta=meta,
                        opponents=[opp],
                        record_traces_count=1,
                    )
                    if rep_res.traces:
                        tracker.record_live_replay(rep_res.traces[0], stage=tag, label=label)
                finally:
                    evaluator.on_games_delta = prev_cb

            try:
                # --- Stage 1A: Full-pool single-card screening ---
                active_adapter = self._current_pilot_adapter(state.get("promoted_adapter_path"))
                pilot_model, pilot_meta = _load_pilot(active_adapter)
                screen_ckpt = self.ckpt_dir / "stage1_screening.json"
                screen_data = _load_json_if_exists(screen_ckpt)
                if screen_data is None:
                    _invalidate_stale_checkpoints(
                        self.ckpt_dir,
                        _downstream_after_stage(self.ckpt_dir, "stage1_screening"),
                    )
                    n_pool = len(self.validator.legal_pool(self.cfg.leader))
                    if self.max_screen_cards is not None:
                        n_pool = min(n_pool, self.max_screen_cards)
                    est_screen_games = (1 + n_pool) * max(1, preset.screen_seeds) * 2
                    tracker.start_stage(
                        "stage1_screening",
                        "Stage 1 快篩",
                        stage_games_total=est_screen_games,
                        detail=f"準備掃描 {n_pool} 張合法卡牌（{self.cfg.search_mode}）",
                    )

                    def _on_screen_progress(info: dict[str, Any]) -> None:
                        top_cid = info.get("top_card")
                        top_txt = (
                            f" · 暫居最佳 {top_cid} ({info.get('top_delta', 0.0):+.3f})"
                            if top_cid
                            else ""
                        )
                        tracker.set_stage_total(
                            info.get("planned_games_total"),
                            detail=(
                                f"輪次 {info['round']}/{info['rounds']} · "
                                f"卡牌 {info['cards_done']}/{info['cards_total']}{top_txt}"
                            ),
                            force=True,
                        )

                    print(
                        f"[stage1-screen] Screening legal pool for {self.cfg.leader} "
                        f"(format={self.cfg.format_name}, mode={self.cfg.search_mode}, "
                        f"seeds={preset.screen_seeds}, device={self.device})...",
                        flush=True,
                    )
                    screen_fn = (
                        bandit_screen_full_pool
                        if self.cfg.search_mode == "hybrid_bandit"
                        else screen_full_pool
                    )
                    scores, ranked, anchor = screen_fn(
                        self.cfg.leader,
                        evaluator,
                        self.validator,
                        screen_seeds=preset.screen_seeds,
                        seed_prefix=f"s1-screen-{self.cfg.seed}",
                        rng_seed=self.cfg.seed,
                        candidate_model=pilot_model,
                        candidate_meta=pilot_meta,
                        max_cards=self.max_screen_cards,
                        on_progress=_on_screen_progress,
                    )
                    screen_data = {
                        "scores": scores,
                        "ranked": ranked,
                        "anchor": {"leader": anchor.leader, "cards": dict(anchor.cards)},
                    }
                    atomic_write_json(screen_ckpt, screen_data)
                card_scores: dict[str, float] = screen_data["scores"]
                ranked_pool: list[str] = screen_data["ranked"]

                # --- Stage 1B: Initial Full-Open GA search ---
                s1_ga_ckpt = self.ckpt_dir / "stage1_ga.json"
                s1_ga_state = _load_json_if_exists(s1_ga_ckpt)
                s1_done = int((s1_ga_state or {}).get("completed_generations", 0))
                if s1_ga_state is None or s1_done < preset.generations_stage1:
                    _invalidate_stale_checkpoints(
                        self.ckpt_dir,
                        _downstream_after_stage(
                            self.ckpt_dir,
                            "stage1_ga",
                            include_cycles=True,
                        ),
                    )
                    s1_total_games = _estimate_ga_games(
                        preset.population_size,
                        preset.elites,
                        preset.halving_seeds,
                        max(0, preset.generations_stage1 - s1_done),
                    )
                    tracker.start_stage(
                        "stage1_ga",
                        "Stage 1 演化",
                        stage_games_total=s1_total_games,
                        detail=f"準備執行 {preset.generations_stage1} 世代演化（pop={preset.population_size}）",
                    )

                    def _on_s1_halving(
                        gen: int, s_idx: int, total_stages: int, num_surv: int, n_seeds: int
                    ) -> None:
                        tracker.set_stage_total(
                            None,
                            detail=(
                                f"世代 {gen + 1}/{preset.generations_stage1} · "
                                f"淘汰輪 {s_idx + 1}/{total_stages}（{num_surv} 副 × {n_seeds * 2} 場）"
                            ),
                            force=True,
                        )

                    def _on_s1_gen(
                        gen: int,
                        gen_best_deck: Deck,
                        gen_best_res: Any,
                        gen_best_score: float,
                        overall_best_deck: Deck,
                        overall_best_res: Any,
                    ) -> None:
                        target_deck = overall_best_deck if overall_best_res is not None else gen_best_deck
                        target_res = overall_best_res if overall_best_res is not None else gen_best_res
                        tracker.update_leading_deck(
                            target_deck,
                            target_res,
                            stage="stage1_ga",
                            gen=gen + 1,
                            score=gen_best_score if overall_best_res is None else None,
                        )
                        mid_gen = preset.generations_stage1 // 2
                        if (gen + 1 == preset.generations_stage1) or (
                            preset.generations_stage1 >= 4 and (gen + 1) == mid_gen
                        ):
                            _capture_live_replay(
                                f"s1_g{gen + 1}",
                                f"Stage 1 世代 {gen + 1}",
                                target_deck,
                                pilot_model,
                                pilot_meta,
                                opp_idx=gen,
                            )

                    print(
                        f"[stage1-ga] Running GA search ({preset.generations_stage1} gens, "
                        f"pop={preset.population_size}, mode={self.cfg.search_mode}, "
                        f"objective={self.cfg.objective})...",
                        flush=True,
                    )
                    s1_ga_state = run_ga_search(
                        stage_name="stage1_ga",
                        leader_id=self.cfg.leader,
                        evaluator=evaluator,
                        validator=self.validator,
                        card_scores=card_scores,
                        population_size=preset.population_size,
                        elites=preset.elites,
                        generations=preset.generations_stage1,
                        halving_seeds=preset.halving_seeds,
                        seed_prefix=f"s1-ga-{self.cfg.seed}",
                        rng_seed=self.cfg.seed + 101,
                        initial_decks=inherited_initial_decks,
                        candidate_model=pilot_model,
                        candidate_meta=pilot_meta,
                        resume_state=s1_ga_state,
                        on_checkpoint=lambda st: atomic_write_json(s1_ga_ckpt, st),
                        search_mode=self.cfg.search_mode,
                        objective=self.cfg.objective,
                        minimax_alpha=self.cfg.minimax_alpha,
                        cvar_k=self.cfg.cvar_k,
                        consistency_penalty=self.cfg.consistency_penalty,
                        on_halving_round=_on_s1_halving,
                        on_gen_complete=_on_s1_gen,
                    )
                    atomic_write_json(s1_ga_ckpt, s1_ga_state)

                current_elites = [
                    Deck(leader=d["leader"], cards=d["cards"]) for d in s1_ga_state["elites"]
                ]
                current_best = Deck(
                    leader=s1_ga_state["best_deck"]["leader"],
                    cards=s1_ga_state["best_deck"]["cards"],
                )
                full_history = list(s1_ga_state["history"])

                # --- Co-evolution cycles: Stage 2 (PPO+LoRA) -> Stage 3 (Refined GA) ---
                for cycle in range(preset.coevolution_cycles):
                    ppo_ckpt = self.ckpt_dir / f"stage2_ppo_c{cycle}.json"
                    ppo_data = _load_json_if_exists(ppo_ckpt)
                    if ppo_data is None:
                        _invalidate_stale_checkpoints(
                            self.ckpt_dir,
                            _downstream_after_stage(self.ckpt_dir, "stage2_ppo", cycle=cycle),
                        )
                        top_decks = current_elites[: max(1, preset.ppo.top_decks_k)]
                        total_ppo_dec = max(1, preset.ppo.iterations * preset.ppo.decisions_per_iter)
                        tracker.start_stage(
                            "stage2_ppo",
                            f"Stage 2 PPO LoRA (輪次 {cycle + 1}/{preset.coevolution_cycles})",
                            stage_games_total=None,
                            detail=f"訓練 {len(top_decks)} 副頂尖牌表的駕駛員 LoRA...",
                        )

                        def _on_ppo_rollout(
                            it_1: int,
                            total_it: int,
                            delta_g: int,
                            dec_done: int,
                            target_dec: int,
                            _t_dec: int = total_ppo_dec,
                        ) -> None:
                            done_units = (it_1 - 1) * preset.ppo.decisions_per_iter + min(
                                dec_done, preset.ppo.decisions_per_iter
                            )
                            tracker.set_stage_progress(
                                done_units,
                                _t_dec,
                                delta_games=delta_g,
                                detail=f"iter {it_1}/{total_it} · 收集決策 {dec_done:,}/{target_dec:,}",
                            )

                        def _on_ppo_iter(
                            done_it: int,
                            total_it: int,
                            entry: dict[str, Any],
                            _t_dec: int = total_ppo_dec,
                        ) -> None:
                            detail_txt = (
                                f"iter {done_it}/{total_it} · "
                                f"rollout WR {entry.get('rollout_wr', 0.0) * 100:.1f}% · "
                                f"kl={entry.get('approx_kl', 0.0):.4f}"
                            )
                            if done_it == total_it:
                                detail_txt += " · 執行回歸守衛驗證..."
                            tracker.set_stage_progress(
                                done_it * preset.ppo.decisions_per_iter,
                                _t_dec,
                                delta_games=0,
                                detail=detail_txt,
                                force=True,
                            )

                        print(
                            f"[stage2-ppo] Cycle {cycle + 1}/{preset.coevolution_cycles}: "
                            f"training LoRA pilot over {len(top_decks)} top decks...",
                            flush=True,
                        )
                        if hasattr(evaluator, "offload_specialists_to_cpu"):
                            evaluator.offload_specialists_to_cpu()
                        ppo_data = train_ppo_lora_pilot(
                            env=env,
                            evaluator=evaluator,
                            leader_id=self.cfg.leader,
                            candidate_decks=top_decks,
                            init_adapter_path=active_adapter,
                            out_dir=self.ckpt_dir / f"ppo_c{cycle}",
                            cfg=preset.ppo,
                            seed_prefix=f"s2-ppo-c{cycle}-{self.cfg.seed}",
                            rng_seed=self.cfg.seed + 200 + cycle * 17,
                            on_iter=_on_ppo_iter,
                            on_rollout_progress=_on_ppo_rollout,
                        )
                        if hasattr(evaluator, "offload_specialists_to_cpu"):
                            evaluator.offload_specialists_to_cpu()
                        atomic_write_json(ppo_ckpt, ppo_data)
                    prev_cycles = list(state.get("ppo_cycles") or [])
                    prev_promoted = state.get("promoted_adapter_path")
                    while len(state["ppo_cycles"]) > cycle:
                        state["ppo_cycles"].pop()
                    if ppo_data.get("promoted") and ppo_data.get("promoted_adapter_path"):
                        state["promoted_adapter_path"] = ppo_data["promoted_adapter_path"]
                    else:
                        recomputed: str | None = None
                        for prev in reversed(state["ppo_cycles"]):
                            if not isinstance(prev, dict):
                                continue
                            cand_ad = prev.get("promoted_adapter_path")
                            if prev.get("promoted") and cand_ad and Path(str(cand_ad)).is_file():
                                recomputed = str(cand_ad)
                                break
                        if recomputed is None:
                            inh_ad = self.ckpt_dir / "inherited_adapter.json"
                            if inh_ad.is_file():
                                recomputed = str(inh_ad)
                        state["promoted_adapter_path"] = recomputed
                    state["ppo_cycles"].append(ppo_data)
                    prev_active_adapter = active_adapter
                    active_adapter = self._current_pilot_adapter(
                        state.get("promoted_adapter_path")
                    )
                    if active_adapter != prev_active_adapter:
                        pilot_model, pilot_meta = _load_pilot(active_adapter)
                    if (
                        state["ppo_cycles"] != prev_cycles
                        or state.get("promoted_adapter_path") != prev_promoted
                    ):
                        atomic_write_json(state_path, state)

                    s3_ckpt = self.ckpt_dir / f"stage3_ga_c{cycle}.json"
                    s3_state = _load_json_if_exists(s3_ckpt)
                    s3_done = int((s3_state or {}).get("completed_generations", 0))
                    if s3_state is None or s3_done < preset.generations_stage3:
                        _invalidate_stale_checkpoints(
                            self.ckpt_dir,
                            _downstream_after_stage(self.ckpt_dir, "stage3_ga", cycle=cycle),
                        )
                        s3_total_games = _estimate_ga_games(
                            preset.population_size,
                            preset.elites,
                            preset.halving_seeds,
                            max(0, preset.generations_stage3 - s3_done),
                        )
                        tracker.start_stage(
                            "stage3_ga",
                            f"Stage 3 精搜演化 (輪次 {cycle + 1}/{preset.coevolution_cycles})",
                            stage_games_total=s3_total_games,
                            detail=f"準備執行 {preset.generations_stage3} 世代精搜...",
                        )

                        def _on_s3_halving(
                            gen: int,
                            s_idx: int,
                            total_stages: int,
                            num_surv: int,
                            n_seeds: int,
                            _c: int = cycle,
                        ) -> None:
                            tracker.set_stage_total(
                                None,
                                detail=(
                                    f"C{_c + 1} 世代 {gen + 1}/{preset.generations_stage3} · "
                                    f"淘汰輪 {s_idx + 1}/{total_stages}（{num_surv} 副 × {n_seeds * 2} 場）"
                                ),
                                force=True,
                            )

                        def _on_s3_gen(
                            gen: int,
                            gen_best_deck: Deck,
                            gen_best_res: Any,
                            gen_best_score: float,
                            overall_best_deck: Deck,
                            overall_best_res: Any,
                            _c: int = cycle,
                            _pm: Any = pilot_model,
                            _pmeta: Any = pilot_meta,
                        ) -> None:
                            target_deck = overall_best_deck if overall_best_res is not None else gen_best_deck
                            target_res = overall_best_res if overall_best_res is not None else gen_best_res
                            tracker.update_leading_deck(
                                target_deck,
                                target_res,
                                stage=f"stage3_ga_c{_c}",
                                gen=gen + 1,
                                score=gen_best_score if overall_best_res is None else None,
                            )
                            if gen + 1 == preset.generations_stage3:
                                _capture_live_replay(
                                    f"s3_c{_c + 1}_g{gen + 1}",
                                    f"Stage 3 C{_c + 1} 世代 {gen + 1}",
                                    target_deck,
                                    _pm,
                                    _pmeta,
                                    opp_idx=_c + 1,
                                )

                        print(
                            f"[stage3-ga] Cycle {cycle + 1}/{preset.coevolution_cycles}: "
                            f"refined GA ({preset.generations_stage3} gens, mode={self.cfg.search_mode}, "
                            f"objective={self.cfg.objective})...",
                            flush=True,
                        )
                        s3_state = run_ga_search(
                            stage_name=f"stage3_ga_c{cycle}",
                            leader_id=self.cfg.leader,
                            evaluator=evaluator,
                            validator=self.validator,
                            card_scores=card_scores,
                            population_size=preset.population_size,
                            elites=preset.elites,
                            generations=preset.generations_stage3,
                            halving_seeds=preset.halving_seeds,
                            seed_prefix=f"s3-ga-c{cycle}-{self.cfg.seed}",
                            rng_seed=self.cfg.seed + 300 + cycle * 23,
                            initial_decks=current_elites,
                            candidate_model=pilot_model,
                            candidate_meta=pilot_meta,
                            resume_state=s3_state,
                            on_checkpoint=lambda st, p=s3_ckpt: atomic_write_json(p, st),
                            search_mode=self.cfg.search_mode,
                            objective=self.cfg.objective,
                            minimax_alpha=self.cfg.minimax_alpha,
                            cvar_k=self.cfg.cvar_k,
                            consistency_penalty=self.cfg.consistency_penalty,
                            on_halving_round=_on_s3_halving,
                            on_gen_complete=_on_s3_gen,
                        )
                        atomic_write_json(s3_ckpt, s3_state)
                    current_elites = [
                        Deck(leader=d["leader"], cards=d["cards"]) for d in s3_state["elites"]
                    ]
                    current_best = Deck(
                        leader=s3_state["best_deck"]["leader"],
                        cards=s3_state["best_deck"]["cards"],
                    )
                    full_history.extend(s3_state["history"])

                # --- Phase 3: Greedy coordinate copy polish (paired statistical gate) ---
                polish_ckpt = self.ckpt_dir / "polish.json"
                polish_data = _load_json_if_exists(polish_ckpt)
                if polish_data is None:
                    _invalidate_stale_checkpoints(
                        self.ckpt_dir,
                        _downstream_after_stage(self.ckpt_dir, "polish"),
                    )
                    tracker.start_stage(
                        "polish",
                        "貪婪微調 (>2 SE)",
                        stage_games_total=preset.polish_max_steps * 25 * 2 * preset.polish_seeds,
                        detail=f"逐張微調最多 {preset.polish_max_steps} 步（paired z ≥ 2）",
                    )

                    def _on_polish_step(
                        step: int,
                        deck_now: Deck,
                        res_now: Any,
                        entry: dict[str, Any],
                    ) -> None:
                        status_txt = "採納" if entry.get("accepted") else "維持"
                        tracker.set_stage_total(
                            None,
                            detail=(
                                f"步驟 {step + 1}/{preset.polish_max_steps} · "
                                f"-{entry['drop']} +{entry['add']} ({status_txt}, Δ={entry['delta_wr']:+.3f})"
                            ),
                            force=True,
                        )
                        tracker.update_leading_deck(
                            deck_now,
                            res_now,
                            stage="polish",
                            gen=step + 1,
                        )

                    print(
                        f"[polish] Running greedy coordinate polish (max_steps={preset.polish_max_steps}, "
                        f"seeds={preset.polish_seeds}, objective={self.cfg.objective})...",
                        flush=True,
                    )
                    polished_deck, polish_log = run_coordinate_polish(
                        start_deck=current_best,
                        evaluator=evaluator,
                        validator=self.validator,
                        ranked_pool=ranked_pool,
                        max_steps=preset.polish_max_steps,
                        polish_seeds=preset.polish_seeds,
                        seed_prefix=f"polish-{self.cfg.seed}",
                        candidate_model=pilot_model,
                        candidate_meta=pilot_meta,
                        rng_seed=self.cfg.seed + 505,
                        search_mode=self.cfg.search_mode,
                        objective=self.cfg.objective,
                        minimax_alpha=self.cfg.minimax_alpha,
                        cvar_k=self.cfg.cvar_k,
                        consistency_penalty=self.cfg.consistency_penalty,
                        on_step_complete=_on_polish_step,
                    )
                    if preset.polish_max_steps > 0:
                        _capture_live_replay(
                            "polish_final",
                            "貪婪微調後",
                            polished_deck,
                            pilot_model,
                            pilot_meta,
                            opp_idx=0,
                        )
                    polish_data = {
                        "champion": {"leader": polished_deck.leader, "cards": dict(polished_deck.cards)},
                        "log": polish_log,
                    }
                    atomic_write_json(polish_ckpt, polish_data)
                champion = Deck(
                    leader=polish_data["champion"]["leader"],
                    cards=polish_data["champion"]["cards"],
                )

                # --- Held-out validation on completely fresh unseen seeds ---
                val_ckpt = self.ckpt_dir / "heldout_validation.json"
                val_data = _load_json_if_exists(val_ckpt)
                if val_data is None:
                    _invalidate_stale_checkpoints(
                        self.ckpt_dir,
                        _downstream_after_stage(self.ckpt_dir, "heldout_validation"),
                    )
                    tracker.start_stage(
                        "heldout_validation",
                        "獨立種子驗證",
                        stage_games_total=(2 if self.human_deck is not None else 1)
                        * preset.heldout_seeds
                        * 2,
                        detail=f"以 {preset.heldout_seeds} 組未見種子評估最終冠軍牌表",
                    )
                    print(
                        f"[heldout] Validating champion on {preset.heldout_seeds} unseen paired seeds (blind variants)...",
                        flush=True,
                    )
                    champ_res = evaluator.evaluate(
                        champion,
                        preset.heldout_seeds,
                        f"heldout-final-{self.cfg.seed}",
                        candidate_model=pilot_model,
                        candidate_meta=pilot_meta,
                        record_traces_count=preset.trace_count,
                        track_cards=True,
                        variant_split="blind",
                    )
                    tracker.update_leading_deck(
                        champion,
                        champ_res,
                        stage="heldout_validation",
                    )
                    # Save replay traces immediately
                    replays_dir = self.reports_dir / "replays"
                    replays_dir.mkdir(parents=True, exist_ok=True)
                    replay_files: list[dict[str, Any]] = []
                    for tr in champ_res.traces:
                        rp = replays_dir / tr.filename
                        rp.write_text(tr.jsonl_text, encoding="utf-8")
                        replay_files.append(
                            {
                                "filename": tr.filename,
                                "opponent_id": tr.opponent_id,
                                "opponent_name": tr.opponent_name,
                                "cand_seat": tr.cand_seat,
                                "won": tr.won,
                                "turns": tr.turns,
                            }
                        )

                    human_summary = None
                    vs_human_diff = None
                    if self.human_deck is not None:
                        human_res = evaluator.evaluate(
                            self.human_deck,
                            preset.heldout_seeds,
                            f"heldout-final-{self.cfg.seed}",
                            candidate_model=pilot_model,
                            candidate_meta=pilot_meta,
                            track_cards=False,
                            variant_split="blind",
                        )
                        human_summary = _eval_summary_dict(human_res)
                        pd = paired_difference(champ_res.per_game_outcomes, human_res.per_game_outcomes)
                        vs_human_diff = {
                            "delta_wr": pd.delta,
                            "se": pd.se,
                            "z_score": pd.z_score,
                            "ci95_low": pd.ci95_low,
                            "ci95_high": pd.ci95_high,
                            "n_pairs": pd.n_pairs,
                            "wins_champion_only": pd.wins_a_only,
                            "wins_human_only": pd.wins_b_only,
                        }

                    has_distinct_blind = any(
                        (not opp.is_mirror)
                        and opp.blind_variant_decks
                        and opp.variant_decks
                        and opp.blind_variant_decks != opp.variant_decks
                        for opp in self.effective_meta
                    )
                    train_vs_blind: dict[str, Any] | None = None
                    if has_distinct_blind:
                        if preset.heldout_seeds <= 64:
                            tvb_seeds = max(1, int(preset.heldout_seeds))
                            print(
                                f"[heldout] Checking train-vs-blind generalization gap ({tvb_seeds} paired seeds)...",
                                flush=True,
                            )
                            tr_res = evaluator.evaluate(
                                champion,
                                tvb_seeds,
                                f"heldout-final-{self.cfg.seed}",
                                candidate_model=pilot_model,
                                candidate_meta=pilot_meta,
                                track_cards=False,
                                variant_split="train",
                            )
                            train_wr = float(tr_res.weighted_wr)
                            blind_wr = float(champ_res.weighted_wr)
                            train_games = int(tr_res.total_games)
                            blind_games = int(champ_res.total_games)
                        else:
                            tvb_seeds = 64
                            tvb_prefix = f"tvb-{self.cfg.seed}"
                            print(
                                f"[heldout] Checking train-vs-blind generalization gap ({tvb_seeds} paired seeds)...",
                                flush=True,
                            )
                            tr_res = evaluator.evaluate(
                                champion,
                                tvb_seeds,
                                tvb_prefix,
                                candidate_model=pilot_model,
                                candidate_meta=pilot_meta,
                                track_cards=False,
                                variant_split="train",
                            )
                            bl_tvb_res = evaluator.evaluate(
                                champion,
                                tvb_seeds,
                                tvb_prefix,
                                candidate_model=pilot_model,
                                candidate_meta=pilot_meta,
                                track_cards=False,
                                variant_split="blind",
                            )
                            train_wr = float(tr_res.weighted_wr)
                            blind_wr = float(bl_tvb_res.weighted_wr)
                            train_games = int(tr_res.total_games)
                            blind_games = int(bl_tvb_res.total_games)
                        gap = float(train_wr - blind_wr)
                        train_vs_blind = {
                            "train_wr": train_wr,
                            "blind_wr": blind_wr,
                            "gap": gap,
                            "train_games": train_games,
                            "blind_games": blind_games,
                            "seeds": tvb_seeds,
                            "overfit_warning": bool(gap >= 0.05),
                        }

                    champ_summary = _eval_summary_dict(champ_res)
                    opponent_audit = build_opponent_strength_audit(
                        champ_summary["per_matchup"],
                        (human_summary or {}).get("per_matchup"),
                        self.effective_meta,
                        self.adapters_dir,
                    )

                    counter_adaptation: dict[str, Any] | None = None
                    if self.cfg.counter_adapt_top_k > 0:
                        print(
                            f"[counter-adapt] Stress-testing top {self.cfg.counter_adapt_top_k} meta opponents...",
                            flush=True,
                        )
                        counter_adaptation = run_counter_adaptation_stress_test(
                            env=env,
                            evaluator=evaluator,
                            champion=champion,
                            champion_model=pilot_model,
                            champion_meta=pilot_meta,
                            top_k=self.cfg.counter_adapt_top_k,
                            adapt_iters=min(4, max(1, preset.ppo.iterations)),
                            decisions_per_iter=min(4096, max(16, preset.ppo.decisions_per_iter)),
                            eval_seeds=min(32, max(1, preset.heldout_seeds)),
                            seed_prefix=f"counter-{self.cfg.seed}",
                            rng_seed=self.cfg.seed + 77,
                        )

                    val_data = {
                        "champion": champ_summary,
                        "card_stats": {k: v.to_dict() for k, v in champ_res.card_stats.items()},
                        "card_stats_raw": {
                            k: {
                                "total_games": v.total_games,
                                "opening_games": v.opening_games,
                                "opening_wins": v.opening_wins,
                                "drawn_games": v.drawn_games,
                                "drawn_wins": v.drawn_wins,
                                "played_games": v.played_games,
                                "played_wins": v.played_wins,
                            }
                            for k, v in champ_res.card_stats.items()
                        },
                        "human_baseline": human_summary,
                        "vs_human_paired": vs_human_diff,
                        "train_vs_blind": train_vs_blind,
                        "opponent_audit": opponent_audit,
                        "counter_adaptation": counter_adaptation,
                        "replays": replay_files,
                    }
                    atomic_write_json(val_ckpt, val_data)

                # --- Per-card ablation & attribution ---
                attr_ckpt = self.ckpt_dir / "attribution.json"
                attr_data = _load_json_if_exists(attr_ckpt)
                if attr_data is None:
                    tracker.start_stage(
                        "attribution",
                        "單卡歸因與報表",
                        stage_games_total=(1 + min(preset.ablation_top_n, len(champion.cards)))
                        * preset.ablation_seeds
                        * 2,
                        detail=f"執行前 {preset.ablation_top_n} 張單卡移除消融實驗",
                    )
                    print(
                        f"[ablation] Running paired per-card ablation ({preset.ablation_seeds} seeds, top {preset.ablation_top_n} cards)...",
                        flush=True,
                    )
                    analyzer = AblationAnalyzer(evaluator, self.validator)
                    ab_entries = analyzer.analyze(
                        champion,
                        ranked_pool,
                        total_seeds=preset.ablation_seeds,
                        seed_prefix=f"ablation-{self.cfg.seed}",
                        top_n=preset.ablation_top_n,
                        candidate_model=pilot_model,
                        candidate_meta=pilot_meta,
                    )
                    from .evaluator import CardGameStats

                    cs_objs = {
                        cid: CardGameStats(**raw) for cid, raw in val_data["card_stats_raw"].items()
                    }
                    attribution_rows = merge_card_attribution(
                        champion,
                        self.catalog,
                        cs_objs,
                        ab_entries,
                        opponent_names={o.id: o.name for o in self.effective_meta},
                    )
                    h_diff = human_vs_champion_diff(champion, self.human_deck, self.catalog)
                    attr_data = {
                        "ablation": [e.to_dict() for e in ab_entries],
                        "attribution_rows": attribution_rows,
                        "human_diff": h_diff,
                    }
                    atomic_write_json(attr_ckpt, attr_data)
            finally:
                evaluator.on_games_delta = None

        # --- Reporting (all deliverables including interactive dashboard.html) ---
        constraints_dict = asdict(self.cfg.constraints.normalized())
        resumed_from_str = str(self.cfg.resume_from) if self.cfg.resume_from is not None else None
        report_paths = generate_all_reports(
            reports_dir=self.reports_dir,
            leader_id=self.cfg.leader,
            preset_name=preset.name,
            champion=champion,
            catalog=self.catalog,
            validation=val_data,
            attribution_rows=attr_data["attribution_rows"],
            human_diff=attr_data["human_diff"],
            history=full_history,
            ppo_cycles=state["ppo_cycles"],
            polish_log=polish_data["log"],
            promoted_adapter=state.get("promoted_adapter_path"),
            format_name=self.cfg.format_name,
            objective=self.cfg.objective,
            minimax_alpha=self.cfg.minimax_alpha,
            search_mode=self.cfg.search_mode,
            constraints=constraints_dict,
            cvar_k=self.cfg.cvar_k,
            consistency_penalty=self.cfg.consistency_penalty,
            multi_variant_opponents=self.cfg.multi_variant_opponents,
            use_compile=self.cfg.use_compile,
            resumed_from=resumed_from_str,
        )
        summary = {
            "leader": self.cfg.leader,
            "format_name": self.cfg.format_name,
            "objective": self.cfg.objective,
            "minimax_alpha": self.cfg.minimax_alpha,
            "cvar_k": self.cfg.cvar_k,
            "consistency_penalty": self.cfg.consistency_penalty,
            "search_mode": self.cfg.search_mode,
            "constraints": constraints_dict,
            "resumed_from": resumed_from_str,
            "champion_id": champion.short_id(),
            "champion_cards": dict(champion.cards),
            "heldout_wr": val_data["champion"]["weighted_wr"],
            "heldout_se": val_data["champion"]["weighted_se"],
            "ci95_low": val_data["champion"]["ci95_low"],
            "ci95_high": val_data["champion"]["ci95_high"],
            "vs_human_paired": val_data.get("vs_human_paired"),
            "train_vs_blind": val_data.get("train_vs_blind"),
            "opponent_audit": val_data.get("opponent_audit"),
            "counter_adaptation": val_data.get("counter_adaptation"),
            "promoted_adapter_path": state.get("promoted_adapter_path"),
            "report_paths": report_paths,
        }
        atomic_write_json(self.ckpt_dir / "final_summary.json", summary)
        tracker.finish()
        return summary
