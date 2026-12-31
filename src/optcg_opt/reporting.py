"""Generate all 5 deliverables: decklist/summary, matchup CSV, card attribution CSV, charts, and replays."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .legality import CardCatalog, Deck
from .search import sanitize_json_value
from .web_report import generate_interactive_dashboard


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def _plot_evolution_curve(
    out_path: Path,
    history: list[dict[str, Any]],
    human_wr: float | None,
    leader_id: str,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    if history:
        xs = list(range(len(history)))
        best_wr = [h["best_wr"] * 100.0 for h in history]
        best_se = [h.get("best_se", 0.0) * 100.0 for h in history]
        mean_wr = [h["mean_wr"] * 100.0 for h in history]
        labels = [f"{h['stage'].replace('_ga', '').replace('stage', 'S')}-G{h['gen']}" for h in history]

        ax.plot(xs, best_wr, marker="o", linewidth=2.2, color="#1d4ed8", label="Generation Best WR")
        ax.fill_between(
            xs,
            [b - 1.96 * s for b, s in zip(best_wr, best_se)],
            [b + 1.96 * s for b, s in zip(best_wr, best_se)],
            alpha=0.16,
            color="#1d4ed8",
            label="95% CI (Best)",
        )
        ax.plot(xs, mean_wr, marker="s", linestyle="--", linewidth=1.6, color="#059669", label="Population Mean WR")

        # Mark co-evolution stage transitions
        prev_stage = history[0]["stage"]
        for i, h in enumerate(history):
            if h["stage"] != prev_stage:
                ax.axvline(i - 0.5, color="#dc2626", linestyle=":", linewidth=1.4, alpha=0.8)
                ax.text(
                    i - 0.4,
                    ax.get_ylim()[1] if i > 0 else max(best_wr),
                    h["stage"],
                    fontsize=8,
                    color="#dc2626",
                    va="top",
                )
                prev_stage = h["stage"]

        step = max(1, len(xs) // 12)
        ax.set_xticks(xs[::step])
        ax.set_xticklabels(labels[::step], rotation=30, ha="right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No evolution history", ha="center", va="center", transform=ax.transAxes)

    if human_wr is not None:
        ax.axhline(
            human_wr * 100.0,
            color="#ea580c",
            linestyle="-.",
            linewidth=1.6,
            label=f"Human Baseline ({human_wr * 100:.1f}%)",
        )

    ax.set_title(f"{leader_id} — Deck Evolution Win-Rate Curve", fontsize=13, fontweight="bold")
    ax.set_ylabel("Weighted Meta Win Rate (%)")
    ax.set_xlabel("Stage / Generation")
    ax.grid(True, linestyle="--", alpha=0.35)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_card_heatmap(
    out_path: Path,
    history: list[dict[str, Any]],
    champion: Deck,
    catalog: CardCatalog,
    leader_id: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=160)
    if history:
        # Select top 18 cards by final champion count + mean appearance across history
        score: dict[str, float] = {}
        for cid, qty in champion.cards.items():
            score[cid] = score.get(cid, 0.0) + qty * 2.0
        for h in history:
            for cid, avg_q in (h.get("avg_copies") or {}).items():
                score[cid] = score.get(cid, 0.0) + float(avg_q)
        top_cards = [c for c, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:18]]

        mat = np.zeros((len(top_cards), len(history)), dtype=np.float32)
        for j, h in enumerate(history):
            avg_map = h.get("avg_copies") or {}
            for i, cid in enumerate(top_cards):
                mat[i, j] = float(avg_map.get(cid, 0.0))

        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=max(4.0, float(mat.max())))
        cbar = fig.colorbar(im, ax=ax, shrink=0.85)
        cbar.set_label("Avg Copies in Population")

        y_labels = []
        for cid in top_cards:
            info = catalog.get_card(cid)
            short_name = (info.name[:16] + "…") if info and len(info.name) > 17 else (info.name if info else cid)
            y_labels.append(f"{cid} {short_name}")
        ax.set_yticks(range(len(top_cards)))
        ax.set_yticklabels(y_labels, fontsize=8)

        x_labels = [f"{h['stage'].replace('_ga', '').replace('stage', 'S')}-G{h['gen']}" for h in history]
        step = max(1, len(x_labels) // 12)
        ax.set_xticks(range(0, len(x_labels), step))
        ax.set_xticklabels(x_labels[::step], rotation=30, ha="right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No history available", ha="center", va="center", transform=ax.transAxes)

    ax.set_title(f"{leader_id} — Card Slot Evolution Heatmap", fontsize=13, fontweight="bold")
    ax.set_xlabel("Stage / Generation")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_human_vs_ai_diff(
    out_path: Path,
    human_diff: dict[str, Any],
    leader_id: str,
) -> None:
    rows = (human_diff.get("diff_rows") or [])[:20]
    fig, ax = plt.subplots(figsize=(9, max(4.2, 0.34 * max(len(rows), 4) + 1.5)), dpi=160)
    if rows:
        labels = [
            f"{r['card_id']} ({r['human_copies']}→{r['champion_copies']})"
            for r in reversed(rows)
        ]
        deltas = [r["delta"] for r in reversed(rows)]
        colors = ["#059669" if d > 0 else "#dc2626" for d in deltas]
        ax.barh(range(len(deltas)), deltas, color=colors, edgecolor="white")
        ax.axvline(0, color="#374151", linewidth=1.0)
        ax.set_yticks(range(len(deltas)))
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Copy Count Change (AI Champion − Human Baseline)")
        ax.set_title(
            f"{leader_id} — Champion vs Human List (Overlap: {human_diff.get('overlap_pct', 0)*100:.1f}%)",
            fontsize=12,
            fontweight="bold",
        )
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    else:
        msg = (
            "Champion matches Human List identically"
            if human_diff.get("has_human_baseline")
            else "No Human Baseline list available for this Leader"
        )
        ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, fontsize=11)
        ax.set_title(f"{leader_id} — Champion vs Human List", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_reports(
    *,
    reports_dir: Path,
    leader_id: str,
    preset_name: str,
    champion: Deck,
    catalog: CardCatalog,
    validation: dict[str, Any],
    attribution_rows: list[dict[str, Any]],
    human_diff: dict[str, Any],
    history: list[dict[str, Any]],
    ppo_cycles: list[dict[str, Any]],
    polish_log: list[dict[str, Any]],
    promoted_adapter: str | None,
    format_name: str = "standard",
    objective: str = "weighted",
    minimax_alpha: float = 0.25,
    search_mode: str = "hybrid_bandit",
    constraints: dict[str, Any] | None = None,
    cvar_k: int = 3,
    consistency_penalty: float = 0.015,
    multi_variant_opponents: bool = True,
    use_compile: bool = False,
    resumed_from: str | None = None,
) -> dict[str, Any]:
    """Write all output deliverables (including offline dashboard.html) and return file paths."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    replays_dir = reports_dir / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)

    # 1. Simulator-ready 50-card decklist
    deck_txt_path = reports_dir / "champion_deck.txt"
    deck_txt_path.write_text(champion.to_sim_text(), encoding="utf-8")

    # 2. Matchup win-rate matrix CSV
    matchup_rows = validation["champion"]["per_matchup"]
    matchup_csv_path = reports_dir / "matchup_matrix.csv"
    _write_csv(
        matchup_csv_path,
        [
            "opponent_id",
            "opponent_name",
            "weight",
            "is_mirror",
            "games",
            "wins",
            "win_rate",
            "p1_games",
            "p1_wins",
            "p1_win_rate",
            "p2_games",
            "p2_wins",
            "p2_win_rate",
            "truncated",
        ],
        matchup_rows,
    )

    # 3. Card attribution CSV
    attr_csv_path = reports_dir / "card_attribution.csv"
    _write_csv(
        attr_csv_path,
        [
            "card_id",
            "name",
            "category",
            "cost",
            "counter",
            "copies",
            "role_label_zh",
            "ablation_replacement",
            "ablation_delta_wr",
            "ablation_se",
            "ablation_z",
            "positive_matchups",
            "total_matchups",
            "top_matchup",
            "top_matchup_delta",
            "opening_games",
            "opening_wr",
            "drawn_games",
            "drawn_wr",
            "played_games",
            "played_wr",
            "play_rate",
        ],
        attribution_rows,
    )

    # 4. Visual charts
    human_wr = (
        validation["human_baseline"]["weighted_wr"]
        if validation.get("human_baseline") is not None
        else None
    )
    evo_png = reports_dir / "evolution_curve.png"
    heat_png = reports_dir / "card_slot_heatmap.png"
    diff_png = reports_dir / "human_vs_ai_diff.png"
    _plot_evolution_curve(evo_png, history, human_wr, leader_id)
    _plot_card_heatmap(heat_png, history, champion, catalog, leader_id)
    _plot_human_vs_ai_diff(diff_png, human_diff, leader_id)

    # 5. Summary JSON + Markdown
    leader_info = catalog.get_card(leader_id)
    leader_name = f"{leader_info.name} ({leader_id})" if leader_info else leader_id
    champ_val = validation["champion"]
    vs_h = validation.get("vs_human_paired")
    train_vs_blind = validation.get("train_vs_blind")
    opponent_audit = validation.get("opponent_audit")
    counter_adaptation = validation.get("counter_adaptation")
    profile = catalog.deck_profile(champion)

    obj_detail = (
        f"cvar_k={cvar_k}, penalty={consistency_penalty:.3f}"
        if objective == "robust_core"
        else f"α={minimax_alpha:.2f}"
    )
    md_lines = [
        f"# OPTCG Optimal Decklist Report — {leader_name}",
        "",
        f"- **Preset**: `{preset_name}` | **Format**: `{format_name}` | **Search Mode**: `{search_mode}` | **Objective**: `{objective}` ({obj_detail})",
        f"- **Champion ID**: `{champion.short_id()}`",
        (
            f"- **Held-out Meta Win Rate**: **{champ_val['weighted_wr']*100:.2f}%** "
            f"(±{champ_val['weighted_se']*100:.2f}% SE, 95% CI: "
            f"[{champ_val['ci95_low']*100:.2f}%, {champ_val['ci95_high']*100:.2f}%], "
            f"n={champ_val['total_games']} games, {champ_val['total_truncated']} truncated)"
        ),
    ]
    if resumed_from:
        md_lines.append(f"- **Resumed / Deepened From**: `{resumed_from}`")
    if vs_h is not None and human_wr is not None:
        md_lines.append(
            f"- **vs Human Baseline ({human_wr*100:.2f}%)**: "
            f"paired **Δ = {vs_h['delta_wr']*100:+.2f}%** "
            f"(±{vs_h['se']*100:.2f}% SE, z={vs_h['z_score']:.2f}, "
            f"discordant W/L = {vs_h['wins_champion_only']}/{vs_h['wins_human_only']}, "
            f"n_pairs={vs_h['n_pairs']})"
        )
    if promoted_adapter:
        md_lines.append(f"- **Promoted Stage-2 LoRA Pilot**: `{promoted_adapter}`")
    md_lines.append(
        f"- **Profile**: {profile['unique_cards']} unique cards | "
        f"2k Counters: {profile['counter_2k']} | 1k Counters: {profile['counter_1k']} | "
        f"Non-counters: {profile['non_counter']} | Triggers: {profile['triggers']}"
    )

    md_lines += ["", "## 1. Final 50-Card Decklist (Import Format)", "", "```text", champion.to_sim_text().rstrip(), "```"]

    md_lines += [
        "",
        "## 2. Matchup Matrix (Going 1st vs Going 2nd)",
        "",
        "| Opponent | Weight | Games | Overall WR | Going 1st (P1) | Going 2nd (P2) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in matchup_rows:
        md_lines.append(
            f"| {m['opponent_name']} (`{m['opponent_id']}`) | {m['weight']*100:.1f}% | "
            f"{m['games']} | {m['win_rate']*100:.1f}% | "
            f"{m['p1_win_rate']*100:.1f}% ({m['p1_wins']}/{m['p1_games']}) | "
            f"{m['p2_win_rate']*100:.1f}% ({m['p2_wins']}/{m['p2_games']}) |"
        )

    md_lines += [
        "",
        "## 3. Per-Card Attribution (Ablation ΔWR + In-Game Stats)",
        "",
        "| Card | Name | Qty | Role | Ablation ΔWR | z | Pos Matchups | Top Matchup | Open WR | Drawn WR | Played WR | Play Rate |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in attribution_rows:
        ab_d = f"{r['ablation_delta_wr']*100:+.2f}%" if r["ablation_delta_wr"] is not None else "—"
        ab_z = f"{r['ablation_z']:.2f}" if r["ablation_z"] is not None else "—"
        role_txt = str(r.get("role_label_zh") or r.get("role") or "—")
        tot_m = r.get("total_matchups")
        pos_txt = f"{r.get('positive_matchups', 0)}/{tot_m}" if tot_m else "—"
        top_m = str(r.get("top_matchup") or "")
        top_d = r.get("top_matchup_delta")
        if top_m and top_d is not None:
            top_txt = f"{top_m} ({top_d*100:+.1f}%)"
        elif top_m:
            top_txt = top_m
        else:
            top_txt = "—"
        md_lines.append(
            f"| `{r['card_id']}` | {r['name']} | {r['copies']} | {role_txt} | {ab_d} | {ab_z} | "
            f"{pos_txt} | {top_txt} | "
            f"{_fmt_pct(r['opening_wr'])} | {_fmt_pct(r['drawn_wr'])} | "
            f"{_fmt_pct(r['played_wr'])} | {r['play_rate']*100:.1f}% |"
        )

    if isinstance(train_vs_blind, dict):
        md_lines += [
            "",
            "## Train vs Blind Generalization Gap",
            "",
            "| Split | Win Rate | Games |",
            "| --- | ---: | ---: |",
            f"| Train Variants | {_fmt_pct(train_vs_blind.get('train_wr'))} | {train_vs_blind.get('train_games', 0)} |",
            f"| Blind Variants | {_fmt_pct(train_vs_blind.get('blind_wr'))} | {train_vs_blind.get('blind_games', 0)} |",
        ]
        gap = train_vs_blind.get("gap")
        if gap is not None:
            md_lines.append("")
            md_lines.append(f"- **Generalization Gap (Train − Blind)**: **{gap*100:+.2f}%**")

    if isinstance(opponent_audit, dict):
        audit_rows = opponent_audit.get("rows") or []
        spec_cnt = int(opponent_audit.get("specialist_count", 0))
        tot_opps = int(opponent_audit.get("total_opponents", len(audit_rows)))
        warn_cnt = sum(1 for row in audit_rows if row.get("status") == "weak_opponent_warning")
        no_spec_cnt = sum(1 for row in audit_rows if row.get("status") == "no_specialist")
        md_lines += [
            "",
            "## Opponent Strength Audit",
            "",
            (
                f"- **Specialist Coverage**: {spec_cnt}/{tot_opps} "
                f"({'all specialists' if opponent_audit.get('all_specialists') else 'missing specialists'})"
                f" | **Warnings**: {warn_cnt} weak-opponent, {no_spec_cnt} no-specialist"
            ),
            "",
            "| Opponent | Leader | Weight | Specialist | Champ WR | Human WR | Games | Status |",
            "| --- | --- | ---: | :---: | ---: | ---: | ---: | --- |",
        ]
        for row in audit_rows:
            spec_flag = "Yes" if row.get("has_specialist") else "No"
            md_lines.append(
                f"| {row.get('opponent_name', row.get('opponent_id', ''))} (`{row.get('opponent_id', '')}`) | "
                f"`{row.get('leader', '')}` | {float(row.get('weight', 0.0))*100:.1f}% | {spec_flag} | "
                f"{_fmt_pct(row.get('champ_wr'))} | {_fmt_pct(row.get('human_wr'))} | "
                f"{row.get('games', 0)} | `{row.get('status', 'ok')}` |"
            )

    if isinstance(counter_adaptation, dict) and (counter_adaptation.get("rows") or counter_adaptation.get("tested", 0)):
        ca_rows = counter_adaptation.get("rows") or []
        md_lines += [
            "",
            "## Counter-Adaptation Stress Test",
            "",
            f"- **Opponents Tested**: {counter_adaptation.get('tested', len(ca_rows))}",
            "",
            "| Opponent | Leader | Before WR | After WR | ΔWR | Games |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for row in ca_rows:
            ca_delta = row.get("delta_wr")
            delta_txt = f"{ca_delta*100:+.2f}%" if ca_delta is not None else "—"
            md_lines.append(
                f"| {row.get('opponent_name', row.get('opponent_id', ''))} (`{row.get('opponent_id', '')}`) | "
                f"`{row.get('leader', '')}` | {_fmt_pct(row.get('before_wr'))} | "
                f"{_fmt_pct(row.get('after_wr'))} | {delta_txt} | {row.get('games', 0)} |"
            )

    md_lines += [
        "",
        "## 4. Visual Charts & Interactive Dashboard",
        "",
        "- `dashboard.html` — Offline self-contained interactive report (zero CDN)",
        "- `evolution_curve.png` — Best & mean Meta win rate across co-evolution stages",
        "- `card_slot_heatmap.png` — Population average copy counts across generations",
        "- `human_vs_ai_diff.png` — Copy-count differences vs human tournament baseline",
    ]

    if ppo_cycles:
        md_lines += ["", "## Stage-2 PPO + LoRA Co-Evolution Summary", ""]
        for i, pc in enumerate(ppo_cycles):
            status = "PROMOTED" if pc.get("promoted") else "KEPT PREVIOUS"
            md_lines.append(
                f"- Cycle {i+1}: **{status}** "
                f"(Δ={pc.get('pilot_delta_wr', 0.0)*100:+.2f}% ± {pc.get('pilot_delta_se', 0.0)*100:.2f}%, "
                f"z={pc.get('pilot_delta_z', 0.0):.2f}, n_pairs={pc.get('pilot_pairs', 0)})"
            )

    replays = validation.get("replays") or []
    md_lines += ["", "## 5. Representative Replays (Open OPTCG Web Viewer)", ""]
    if replays:
        md_lines.append(
            "Load any `.jsonl` file below in https://daavoo.github.io/open-optcg/#replay :"
        )
        for rep in replays:
            tag = "WIN" if rep["won"] else "LOSS"
            md_lines.append(
                f"- `replays/{rep['filename']}` — {tag} vs {rep['opponent_name']} "
                f"({rep['cand_seat'].upper()}, {rep['turns']} turns)"
            )
    else:
        md_lines.append("- No replays captured.")

    summary_md_path = reports_dir / "summary.md"
    summary_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    summary_json_path = reports_dir / "summary.json"
    summary_payload = {
        "leader": leader_id,
        "leader_name": leader_info.name if leader_info else leader_id,
        "preset": preset_name,
        "format_name": format_name,
        "objective": objective,
        "minimax_alpha": minimax_alpha,
        "search_mode": search_mode,
        "cvar_k": cvar_k,
        "consistency_penalty": consistency_penalty,
        "multi_variant_opponents": multi_variant_opponents,
        "use_compile": use_compile,
        "resumed_from": resumed_from,
        "constraints": constraints or {},
        "champion_id": champion.short_id(),
        "champion_cards": dict(champion.cards),
        "champion_profile": profile,
        "validation": validation,
        "train_vs_blind": train_vs_blind,
        "opponent_audit": opponent_audit,
        "counter_adaptation": counter_adaptation,
        "human_diff": human_diff,
        "ppo_cycles": ppo_cycles,
        "polish_log": polish_log,
        "promoted_adapter": promoted_adapter,
        "attribution_rows": attribution_rows,
        "history": history,
    }
    summary_json_path.write_text(
        json.dumps(sanitize_json_value(summary_payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    dashboard_path = generate_interactive_dashboard(
        summary_payload,
        reports_dir / "dashboard.html",
        champion.to_sim_text(),
    )

    return {
        "champion_deck_txt": str(deck_txt_path),
        "matchup_matrix_csv": str(matchup_csv_path),
        "card_attribution_csv": str(attr_csv_path),
        "evolution_curve_png": str(evo_png),
        "card_slot_heatmap_png": str(heat_png),
        "human_vs_ai_diff_png": str(diff_png),
        "summary_md": str(summary_md_path),
        "summary_json": str(summary_json_path),
        "dashboard_html": str(dashboard_path),
        "replays_dir": str(replays_dir),
    }
