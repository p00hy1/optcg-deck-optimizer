"""Checkpoint/resume co-evolution orchestrator linking screening, GA, PPO+LoRA, polish, validation, and reporting."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .advanced_search import bandit_screen_full_pool
from .analysis import (
    AblationAnalyzer,
    human_vs_champion_diff,
    merge_card_attribution,
    paired_difference,
)
from .config import RunConfig, build_effective_meta
from .env import NativeRustEnv
from .evaluator import PairedEvaluator
from .legality import CardCatalog, Deck, DeckValidator
from .model import load_compact_pack, resolve_device
from .ppo_lora import train_ppo_lora_pilot
from .reporting import generate_all_reports
from .search import (
    atomic_write_json,
    run_coordinate_polish,
    run_ga_search,
    screen_full_pool,
)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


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


class CoEvolutionOrchestrator:
    """Runs the full crash-resilient co-evolution pipeline with atomic Drive checkpoints."""

    def __init__(self, cfg: RunConfig, *, max_screen_cards: int | None = None) -> None:
        self.cfg = cfg
        self.max_screen_cards = max_screen_cards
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
        self.device = resolve_device(cfg.device)
        self.base_pack_path = self.artifacts_dir / "models" / cfg.model_release / "scorer-model.json"
        self.adapters_dir = self.artifacts_dir / "models" / cfg.model_release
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
            "search_mode": self.cfg.search_mode,
            "constraints": asdict(self.cfg.constraints.normalized()),
            "history": [],
            "ppo_cycles": [],
            "promoted_adapter_path": None,
        }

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
            )

            def _load_pilot(adapter_path: Path | None):
                if adapter_path is not None and adapter_path.is_file():
                    return load_compact_pack(
                        self.base_pack_path,
                        adapter_path,
                        device=self.device,
                        env_card_rows=evaluator.env_card_rows,
                    )
                return evaluator.base_model, evaluator.base_meta

            # --- Stage 1A: Full-pool single-card screening ---
            active_adapter = self._current_pilot_adapter(state.get("promoted_adapter_path"))
            pilot_model, pilot_meta = _load_pilot(active_adapter)
            screen_ckpt = self.ckpt_dir / "stage1_screening.json"
            screen_data = _load_json_if_exists(screen_ckpt)
            if screen_data is None:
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
            if s1_ga_state is None or s1_ga_state.get("completed_generations", 0) < preset.generations_stage1:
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
                    candidate_model=pilot_model,
                    candidate_meta=pilot_meta,
                    resume_state=s1_ga_state,
                    on_checkpoint=lambda st: atomic_write_json(s1_ga_ckpt, st),
                    search_mode=self.cfg.search_mode,
                    objective=self.cfg.objective,
                    minimax_alpha=self.cfg.minimax_alpha,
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
                    top_decks = current_elites[: max(1, preset.ppo.top_decks_k)]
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
                    )
                    if hasattr(evaluator, "offload_specialists_to_cpu"):
                        evaluator.offload_specialists_to_cpu()
                    atomic_write_json(ppo_ckpt, ppo_data)
                if ppo_data.get("promoted") and ppo_data.get("promoted_adapter_path"):
                    state["promoted_adapter_path"] = ppo_data["promoted_adapter_path"]
                    active_adapter = self._current_pilot_adapter(state["promoted_adapter_path"])
                    pilot_model, pilot_meta = _load_pilot(active_adapter)
                if len(state["ppo_cycles"]) <= cycle:
                    state["ppo_cycles"].append(ppo_data)
                    atomic_write_json(state_path, state)

                s3_ckpt = self.ckpt_dir / f"stage3_ga_c{cycle}.json"
                s3_state = _load_json_if_exists(s3_ckpt)
                if s3_state is None or s3_state.get("completed_generations", 0) < preset.generations_stage3:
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
                print(
                    f"[heldout] Validating champion on {preset.heldout_seeds} unseen paired seeds...",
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

                val_data = {
                    "champion": _eval_summary_dict(champ_res),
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
                    "replays": replay_files,
                }
                atomic_write_json(val_ckpt, val_data)

            # --- Per-card ablation & attribution ---
            attr_ckpt = self.ckpt_dir / "attribution.json"
            attr_data = _load_json_if_exists(attr_ckpt)
            if attr_data is None:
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
                    champion, self.catalog, cs_objs, ab_entries
                )
                h_diff = human_vs_champion_diff(champion, self.human_deck, self.catalog)
                attr_data = {
                    "ablation": [e.to_dict() for e in ab_entries],
                    "attribution_rows": attribution_rows,
                    "human_diff": h_diff,
                }
                atomic_write_json(attr_ckpt, attr_data)

        # --- Reporting (all deliverables including interactive dashboard.html) ---
        constraints_dict = asdict(self.cfg.constraints.normalized())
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
        )
        summary = {
            "leader": self.cfg.leader,
            "format_name": self.cfg.format_name,
            "objective": self.cfg.objective,
            "minimax_alpha": self.cfg.minimax_alpha,
            "search_mode": self.cfg.search_mode,
            "constraints": constraints_dict,
            "champion_id": champion.short_id(),
            "champion_cards": dict(champion.cards),
            "heldout_wr": val_data["champion"]["weighted_wr"],
            "heldout_se": val_data["champion"]["weighted_se"],
            "ci95_low": val_data["champion"]["ci95_low"],
            "ci95_high": val_data["champion"]["ci95_high"],
            "vs_human_paired": val_data.get("vs_human_paired"),
            "promoted_adapter_path": state.get("promoted_adapter_path"),
            "report_paths": report_paths,
        }
        atomic_write_json(self.ckpt_dir / "final_summary.json", summary)
        return summary
