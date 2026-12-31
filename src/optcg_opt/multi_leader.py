"""Multi-Leader dynamic meta orchestrator with cross-leader H2H matrix and offline dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .coevolution import CoEvolutionOrchestrator, _load_json_if_exists
from .config import (
    MetaOpponent,
    MultiLeaderConfig,
    RunConfig,
    normalize_weights,
    resolve_active_model_release,
)
from .env import NativeRustEnv
from .evaluator import PairedEvaluator
from .legality import CardCatalog, Deck
from .model import load_compact_pack, resolve_device
from .search import atomic_write_json
from .web_report import generate_multi_leader_dashboard


def _dedupe_leaders(raw_leaders: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in raw_leaders:
        lid = item.strip().upper()
        if lid and lid not in seen:
            seen.add(lid)
            out.append(lid)
    if not out:
        raise ValueError("MultiLeaderConfig.leaders must contain at least one Leader ID.")
    return out


def _build_dynamic_meta(
    base_opponents: list[MetaOpponent],
    champions: dict[str, dict[str, Any]],
    catalog: CardCatalog,
) -> list[MetaOpponent]:
    """Build next-round Meta opponent list from immutable round-0 baseline + discovered champions."""
    base_clean = [o for o in base_opponents if not o.is_mirror and o.weight > 0]
    if not base_clean:
        base_clean = list(base_opponents)
    mean_weight = (
        sum(o.weight for o in base_clean) / len(base_clean) if base_clean else 1.0
    )

    updated: list[MetaOpponent] = []
    matched_leaders: set[str] = set()
    for opp in base_clean:
        lid = opp.leader.strip().upper()
        if lid in champions:
            matched_leaders.add(lid)
            champ = champions[lid]
            champ_cards = dict(champ["champion_cards"])
            champ_label = f"{opp.name} (AI Champ)"
            updated.append(
                MetaOpponent(
                    id=opp.id,
                    name=champ_label,
                    leader=lid,
                    weight=opp.weight,
                    cards=champ_cards,
                    is_mirror=False,
                    variant_decks=[dict(champ_cards)],
                    variant_labels=[champ_label],
                    blind_variant_decks=[dict(champ_cards)],
                    blind_variant_labels=[champ_label],
                )
            )
        else:
            updated.append(
                MetaOpponent(
                    id=opp.id,
                    name=opp.name,
                    leader=opp.leader,
                    weight=opp.weight,
                    cards=dict(opp.cards) if opp.cards else None,
                    is_mirror=False,
                    variant_decks=[dict(d) for d in opp.variant_decks]
                    if opp.variant_decks
                    else None,
                    variant_labels=list(opp.variant_labels) if opp.variant_labels else None,
                    blind_variant_decks=[dict(d) for d in opp.blind_variant_decks]
                    if opp.blind_variant_decks
                    else None,
                    blind_variant_labels=list(opp.blind_variant_labels)
                    if opp.blind_variant_labels
                    else None,
                )
            )

    for lid in sorted(champions.keys()):
        if lid in matched_leaders:
            continue
        info = catalog.get_card(lid)
        display_name = info.name if info is not None else lid
        champ_cards = dict(champions[lid]["champion_cards"])
        champ_label = f"{display_name} ({lid} AI Champ)"
        updated.append(
            MetaOpponent(
                id=f"CHAMP:{lid}",
                name=champ_label,
                leader=lid,
                weight=mean_weight,
                cards=champ_cards,
                is_mirror=False,
                variant_decks=[dict(champ_cards)],
                variant_labels=[champ_label],
                blind_variant_decks=[dict(champ_cards)],
                blind_variant_labels=[champ_label],
            )
        )

    return normalize_weights(updated)


def _serialize_meta(opps: list[MetaOpponent]) -> list[dict[str, Any]]:
    return [
        {
            "id": o.id,
            "name": o.name,
            "leader": o.leader,
            "weight": o.weight,
            "cards": dict(o.cards) if o.cards else None,
            "is_mirror": o.is_mirror,
            "variant_decks": [dict(d) for d in o.variant_decks] if o.variant_decks else None,
            "variant_labels": list(o.variant_labels) if o.variant_labels else None,
            "blind_variant_decks": [dict(d) for d in o.blind_variant_decks]
            if o.blind_variant_decks
            else None,
            "blind_variant_labels": list(o.blind_variant_labels)
            if o.blind_variant_labels
            else None,
        }
        for o in opps
    ]


def _deserialize_meta(rows: list[dict[str, Any]]) -> list[MetaOpponent]:
    return [
        MetaOpponent(
            id=str(r["id"]),
            name=str(r["name"]),
            leader=str(r["leader"]),
            weight=float(r["weight"]),
            cards=dict(r["cards"]) if r.get("cards") else None,
            is_mirror=bool(r.get("is_mirror", False)),
            variant_decks=[dict(d) for d in r["variant_decks"]]
            if r.get("variant_decks")
            else None,
            variant_labels=[str(x) for x in r["variant_labels"]]
            if r.get("variant_labels")
            else None,
            blind_variant_decks=[dict(d) for d in r["blind_variant_decks"]]
            if r.get("blind_variant_decks")
            else None,
            blind_variant_labels=[str(x) for x in r["blind_variant_labels"]]
            if r.get("blind_variant_labels")
            else None,
        )
        for r in rows
    ]


def _write_multi_summary_md(path: Path, multi_summary: dict[str, Any]) -> None:
    lines = [
        f"# {multi_summary['title']}",
        "",
        (
            f"- **Format**: `{multi_summary['format_name']}` | "
            f"**Preset**: `{multi_summary['preset']}` | "
            f"**Search Mode**: `{multi_summary['search_mode']}` | "
            f"**Objective**: `{multi_summary['objective']}` (α={multi_summary['minimax_alpha']:.2f}) | "
            f"**Dynamic Meta Rounds**: `{multi_summary['dynamic_meta_rounds']}`"
        ),
        "",
        "## Leaderboard",
        "",
        "| Leader | Name | Champion ID | Held-out WR | 95% CI | vs Human Δ | Report |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    leaders = sorted(
        multi_summary["leaders"],
        key=lambda row: row["heldout_wr"] if row["heldout_wr"] is not None else -1.0,
        reverse=True,
    )
    for row in leaders:
        wr = f"{row['heldout_wr'] * 100:.2f}%" if row["heldout_wr"] is not None else "—"
        if row.get("ci95_low") is not None and row.get("ci95_high") is not None:
            ci = f"[{row['ci95_low'] * 100:.1f}%, {row['ci95_high'] * 100:.1f}%]"
        else:
            ci = "—"
        delta = (
            f"{row['vs_human_delta'] * 100:+.2f}%"
            if row.get("vs_human_delta") is not None
            else "—"
        )
        rel = row.get("dashboard_rel_path") or "—"
        lines.append(
            f"| `{row['leader']}` | {row['leader_name']} | `{row['champion_id']}` | "
            f"{wr} | {ci} | {delta} | `{rel}` |"
        )

    leader_ids = [row["leader"] for row in multi_summary["leaders"]]
    h2h_map: dict[tuple[str, str], dict[str, Any]] = {
        (e["row_leader"], e["col_leader"]): e for e in multi_summary["head_to_head"]
    }
    lines += ["", "## Cross-Leader Head-to-Head Matrix", ""]
    header = "| Row \\ Col | " + " | ".join(f"`{lid}`" for lid in leader_ids) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in leader_ids) + " |"
    lines += [header, sep]
    for ri in leader_ids:
        cells = []
        for ci in leader_ids:
            entry = h2h_map.get((ri, ci))
            if entry is None:
                cells.append("—")
            elif ri == ci and int(entry.get("games") or 0) == 0:
                cells.append("50.0% (—)")
            else:
                cells.append(f"{entry['wr'] * 100:.1f}% ({entry['wins']}/{entry['games']})")
        lines.append(f"| `{ri}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Artifacts",
        "",
        "- `multi_leader_dashboard.html` — Offline interactive multi-leader report & heatmap",
        "- `multi_leader_summary.json` — Machine-readable leaderboard, H2H matrix, and round history",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)


class MultiLeaderOrchestrator:
    """Runs isolated CoEvolutionOrchestrator pipelines across Leaders with optional dynamic meta rounds."""

    def __init__(
        self,
        cfg: MultiLeaderConfig,
        *,
        max_screen_cards: int | None = None,
        h2h_seeds: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.leaders = _dedupe_leaders(cfg.leaders)
        self.max_screen_cards = max_screen_cards
        self.h2h_seeds = (
            max(1, int(h2h_seeds))
            if h2h_seeds is not None
            else max(2, min(int(cfg.preset.heldout_seeds), 48))
        )
        self.work_dir = Path(cfg.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = Path(cfg.artifacts_dir)
        self.catalog = CardCatalog.from_json(self.artifacts_dir / "legality-catalog.json")
        self.device = resolve_device(cfg.device)
        self.model_release = resolve_active_model_release(self.artifacts_dir, cfg.model_release)
        self.base_pack_path = (
            self.artifacts_dir / "models" / self.model_release / "scorer-model.json"
        )
        self.adapters_dir = self.artifacts_dir / "models" / self.model_release
        cfg.save(self.work_dir / "multi_leader_config.json")

    def _leader_work_dir(self, leader_id: str, round_idx: int, total_rounds: int) -> Path:
        # Preserve earlier baseline rounds isolated while placing the final round directly under leaders/<leader_id>/.
        if total_rounds == 1 or round_idx == total_rounds - 1:
            return self.work_dir / "leaders" / leader_id
        return self.work_dir / "rounds" / f"r{round_idx}" / "leaders" / leader_id

    def _compute_h2h_matrix(
        self, final_summaries: dict[str, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if len(self.leaders) == 1:
            lid = self.leaders[0]
            return [{"row_leader": lid, "col_leader": lid, "wr": 0.5, "games": 0, "wins": 0}]

        h2h_rows: list[dict[str, Any]] = []
        base_opps = [o for o in self.cfg.meta_opponents if not o.is_mirror and o.weight > 0]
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
                base_opps or list(self.cfg.meta_opponents),
                device=self.device,
                batch_size=self.cfg.batch_size,
                use_compile=self.cfg.use_compile,
            )

            def _load_champion_pilot(leader_id: str):
                promoted = final_summaries[leader_id].get("promoted_adapter_path")
                if promoted and Path(promoted).is_file():
                    return load_compact_pack(
                        self.base_pack_path,
                        Path(promoted),
                        device=self.device,
                        env_card_rows=evaluator.env_card_rows,
                    )
                ad_path = evaluator.adapter_path_for(leader_id)
                if ad_path is not None and ad_path.is_file():
                    return load_compact_pack(
                        self.base_pack_path,
                        ad_path,
                        device=self.device,
                        env_card_rows=evaluator.env_card_rows,
                    )
                return evaluator.base_model, evaluator.base_meta

            champ_decks = {
                lid: Deck(leader=lid, cards=dict(final_summaries[lid]["champion_cards"]))
                for lid in self.leaders
            }
            champ_models = {lid: _load_champion_pilot(lid) for lid in self.leaders}

            # Diagonal entries are mathematically 50/50 on balanced paired seats.
            for lid in self.leaders:
                h2h_rows.append(
                    {"row_leader": lid, "col_leader": lid, "wr": 0.5, "games": 0, "wins": 0}
                )

            for i in range(len(self.leaders)):
                row_id = self.leaders[i]
                row_deck = champ_decks[row_id]
                row_model, row_meta = champ_models[row_id]
                for j in range(i + 1, len(self.leaders)):
                    col_id = self.leaders[j]
                    col_deck = champ_decks[col_id]
                    col_model, col_meta = champ_models[col_id]
                    opp = MetaOpponent(
                        id=f"H2H:{col_id}",
                        name=f"{col_id} Champion",
                        leader=col_id,
                        weight=1.0,
                        cards=dict(col_deck.cards),
                        is_mirror=False,
                    )
                    # Route opponent's specialist/promoted adapter for exact symmetric pairing.
                    prev_entry = evaluator._specialist_cache.get(col_id)
                    evaluator._specialist_cache[col_id] = (col_model, col_meta)
                    evaluator._specialist_cache.move_to_end(col_id)
                    try:
                        res = evaluator.evaluate(
                            row_deck,
                            self.h2h_seeds,
                            f"h2h-{self.cfg.seed}-{row_id}-vs-{col_id}",
                            candidate_model=row_model,
                            candidate_meta=row_meta,
                            opponents=[opp],
                            track_cards=False,
                        )
                    finally:
                        if prev_entry is None:
                            evaluator._specialist_cache.pop(col_id, None)
                        else:
                            evaluator._specialist_cache[col_id] = prev_entry

                    stats = res.per_matchup[0]
                    games = int(stats.games)
                    wins_row = int(stats.wins)
                    wr_row = (wins_row / games) if games > 0 else 0.5
                    h2h_rows.append(
                        {
                            "row_leader": row_id,
                            "col_leader": col_id,
                            "wr": wr_row,
                            "games": games,
                            "wins": wins_row,
                        }
                    )
                    h2h_rows.append(
                        {
                            "row_leader": col_id,
                            "col_leader": row_id,
                            "wr": (1.0 - wr_row) if games > 0 else 0.5,
                            "games": games,
                            "wins": games - wins_row,
                        }
                    )

            if hasattr(evaluator, "clear_specialist_cache"):
                evaluator.clear_specialist_cache()

        return h2h_rows

    def run(self) -> dict[str, Any]:
        total_rounds = max(1, int(self.cfg.dynamic_meta_rounds))
        state_path = self.work_dir / "multi_state.json"
        baseline_meta = [o for o in self.cfg.meta_opponents if not o.is_mirror and o.weight > 0]
        if not baseline_meta:
            baseline_meta = list(self.cfg.meta_opponents)

        state = _load_json_if_exists(state_path) or {
            "leaders": self.leaders,
            "total_rounds": total_rounds,
            "completed_rounds": 0,
            "baseline_meta": _serialize_meta(baseline_meta),
            "rounds": [],
            "head_to_head": None,
        }

        current_meta = _deserialize_meta(state["baseline_meta"])
        for r_info in state["rounds"]:
            if r_info.get("next_meta"):
                current_meta = _deserialize_meta(r_info["next_meta"])

        start_round = int(state["completed_rounds"])
        for round_idx in range(start_round, total_rounds):
            print(
                f"[multi-leader] Round {round_idx + 1}/{total_rounds} "
                f"for leaders={self.leaders} (format={self.cfg.format_name}, mode={self.cfg.search_mode})...",
                flush=True,
            )
            round_summaries: dict[str, dict[str, Any]] = {}
            for l_idx, leader_id in enumerate(self.leaders):
                leader_dir = self._leader_work_dir(leader_id, round_idx, total_rounds)
                child_resume: Path | None = None
                if self.cfg.resume_from is not None and round_idx == 0:
                    cand = Path(self.cfg.resume_from) / "leaders" / leader_id
                    child_resume = cand if cand.is_dir() else None
                run_cfg = RunConfig(
                    leader=leader_id,
                    preset=self.cfg.preset,
                    work_dir=leader_dir,
                    artifacts_dir=self.artifacts_dir,
                    meta_opponents=current_meta,
                    include_mirror=self.cfg.include_mirror,
                    mirror_weight=self.cfg.mirror_weight,
                    seed=self.cfg.seed + round_idx * 1000 + l_idx * 31,
                    workers=self.cfg.workers,
                    batch_size=self.cfg.batch_size,
                    device=self.cfg.device,
                    constraints=self.cfg.constraints,
                    model_release=self.model_release,
                    format_name=self.cfg.format_name,
                    objective=self.cfg.objective,
                    minimax_alpha=self.cfg.minimax_alpha,
                    search_mode=self.cfg.search_mode,
                    cvar_k=self.cfg.cvar_k,
                    consistency_penalty=self.cfg.consistency_penalty,
                    multi_variant_opponents=self.cfg.multi_variant_opponents,
                    train_variants_per_opp=self.cfg.train_variants_per_opp,
                    blind_variants_per_opp=self.cfg.blind_variants_per_opp,
                    use_compile=self.cfg.use_compile,
                    resume_from=child_resume,
                    rerun_screening_on_deepen=self.cfg.rerun_screening_on_deepen,
                    counter_adapt_top_k=self.cfg.counter_adapt_top_k,
                )
                orch = CoEvolutionOrchestrator(run_cfg, max_screen_cards=self.max_screen_cards)
                round_summaries[leader_id] = orch.run()

            next_meta: list[MetaOpponent] | None = None
            if round_idx < total_rounds - 1:
                next_meta = _build_dynamic_meta(
                    _deserialize_meta(state["baseline_meta"]),
                    round_summaries,
                    self.catalog,
                )
                current_meta = next_meta

            state["rounds"].append(
                {
                    "round": round_idx,
                    "summaries": round_summaries,
                    "meta_used": _serialize_meta(
                        _deserialize_meta(state["baseline_meta"])
                        if round_idx == 0
                        else _deserialize_meta(state["rounds"][round_idx - 1]["next_meta"])
                    ),
                    "next_meta": _serialize_meta(next_meta) if next_meta is not None else None,
                }
            )
            state["completed_rounds"] = round_idx + 1
            atomic_write_json(state_path, state)

        final_summaries: dict[str, dict[str, Any]] = state["rounds"][-1]["summaries"]

        if state.get("head_to_head") is None:
            print(
                f"[multi-leader] Computing cross-leader H2H matrix "
                f"({len(self.leaders)} leaders, {self.h2h_seeds} paired seeds/pair)...",
                flush=True,
            )
            h2h_rows = self._compute_h2h_matrix(final_summaries)
            state["head_to_head"] = h2h_rows
            atomic_write_json(state_path, state)
        else:
            h2h_rows = list(state["head_to_head"])

        leader_rows: list[dict[str, Any]] = []
        for lid in self.leaders:
            summ = final_summaries[lid]
            info = self.catalog.get_card(lid)
            deck = Deck(leader=lid, cards=dict(summ["champion_cards"]))
            vs_h = summ.get("vs_human_paired") or {}
            leader_rows.append(
                {
                    "leader": lid,
                    "leader_name": info.name if info is not None else lid,
                    "champion_id": summ["champion_id"],
                    "champion_deck_text": deck.to_sim_text(),
                    "heldout_wr": summ.get("heldout_wr"),
                    "heldout_se": summ.get("heldout_se"),
                    "ci95_low": summ.get("ci95_low"),
                    "ci95_high": summ.get("ci95_high"),
                    "vs_human_delta": vs_h.get("delta_wr"),
                    "objective": self.cfg.objective,
                    "dashboard_rel_path": f"leaders/{lid}/reports/dashboard.html",
                    "format_name": self.cfg.format_name,
                    "promoted_adapter_path": summ.get("promoted_adapter_path"),
                }
            )

        multi_summary: dict[str, Any] = {
            "title": "OPTCG Multi-Leader Meta Dashboard",
            "format_name": self.cfg.format_name,
            "preset": self.cfg.preset.name,
            "objective": self.cfg.objective,
            "minimax_alpha": self.cfg.minimax_alpha,
            "search_mode": self.cfg.search_mode,
            "dynamic_meta_rounds": total_rounds,
            "leaders": leader_rows,
            "head_to_head": h2h_rows,
            "round_history": [
                {
                    "round": r["round"],
                    "leaders": {
                        lid: {
                            "champion_id": s["champion_id"],
                            "heldout_wr": s["heldout_wr"],
                            "heldout_se": s["heldout_se"],
                        }
                        for lid, s in r["summaries"].items()
                    },
                }
                for r in state["rounds"]
            ],
        }

        summary_json_path = self.work_dir / "multi_leader_summary.json"
        summary_md_path = self.work_dir / "multi_leader_summary.md"
        dashboard_path = self.work_dir / "multi_leader_dashboard.html"

        atomic_write_json(summary_json_path, multi_summary)
        _write_multi_summary_md(summary_md_path, multi_summary)
        generate_multi_leader_dashboard(multi_summary, dashboard_path)

        multi_summary["report_paths"] = {
            "multi_leader_summary_json": str(summary_json_path),
            "multi_leader_summary_md": str(summary_md_path),
            "multi_leader_dashboard_html": str(dashboard_path),
        }
        return multi_summary


def load_multi_summary(work_dir: Path) -> dict[str, Any]:
    """Convenience loader for multi_leader_summary.json."""
    return json.loads((Path(work_dir) / "multi_leader_summary.json").read_text(encoding="utf-8"))
