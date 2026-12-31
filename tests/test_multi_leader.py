"""End-to-end test for MultiLeaderOrchestrator with dynamic meta rounds, H2H matrix, offline HTML, and idempotent resume."""

from __future__ import annotations

import json
import math
from pathlib import Path

from optcg_opt.config import MetaOpponent, MultiLeaderConfig, PPOLoRAConfig, PresetConfig
from optcg_opt.multi_leader import MultiLeaderOrchestrator

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / ".cache" / "artifacts"


def _assert_offline_html(path: Path) -> str:
    assert path.is_file() and path.stat().st_size > 0
    content = path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    low = content.lower()
    for token in ("cdn.jsdelivr", "cdnjs.", "fonts.googleapis", "unpkg.com", "<script src="):
        assert token not in low, f"Unexpected external resource reference {token!r} in {path}"
    return content


def test_multi_leader_two_rounds_h2h_and_resume(tmp_path: Path):
    work_dir = tmp_path / "multi_e2e"
    preset = PresetConfig(
        name="tiny-multi",
        description="Tiny 2-leader dynamic meta test preset",
        screen_seeds=1,
        screen_top_k=4,
        population_size=4,
        elites=2,
        generations_stage1=1,
        generations_stage3=0,
        halving_seeds=[1],
        coevolution_cycles=0,
        ppo=PPOLoRAConfig(
            iterations=1,
            decisions_per_iter=64,
            minibatch=32,
            microbatch=16,
            ppo_epochs=1,
            eval_seeds=2,
            top_decks_k=2,
            games_per_batch=4,
        ),
        polish_max_steps=1,
        polish_seeds=1,
        heldout_seeds=2,
        ablation_seeds=1,
        ablation_top_n=1,
        trace_count=1,
    )
    meta = [
        MetaOpponent(id="OP13-004#0", name="Sabo (R/B)", leader="OP13-004", weight=0.5),
        MetaOpponent(id="OP18-021#0", name="Franky (G/P)", leader="OP18-021", weight=0.5),
    ]
    cfg = MultiLeaderConfig(
        leaders=["OP18-060", "OP18-021"],
        preset=preset,
        work_dir=work_dir,
        artifacts_dir=ARTIFACTS,
        meta_opponents=meta,
        dynamic_meta_rounds=2,
        include_mirror=False,
        format_name="standard",
        objective="minimax_blend",
        minimax_alpha=0.25,
        search_mode="hybrid_bandit",
        seed=13,
        workers=2,
        batch_size=16,
        device="cpu",
    )

    orch = MultiLeaderOrchestrator(cfg, max_screen_cards=4, h2h_seeds=2)
    summary = orch.run()

    # Round-0 baseline isolated cleanly under rounds/r0/leaders/*
    for lid in ("OP18-060", "OP18-021"):
        r0_dash = work_dir / "rounds" / "r0" / "leaders" / lid / "reports" / "dashboard.html"
        _assert_offline_html(r0_dash)
        final_dash = work_dir / "leaders" / lid / "reports" / "dashboard.html"
        _assert_offline_html(final_dash)

    # Multi-leader summary JSON / MD / Dashboard exist & are valid offline HTML
    sum_json = work_dir / "multi_leader_summary.json"
    sum_md = work_dir / "multi_leader_summary.md"
    multi_dash = work_dir / "multi_leader_dashboard.html"
    assert sum_json.is_file() and sum_json.stat().st_size > 0
    assert sum_md.is_file() and sum_md.stat().st_size > 0
    dash_html = _assert_offline_html(multi_dash)
    assert "leaders/OP18-060/reports/dashboard.html" in dash_html
    assert "leaders/OP18-021/reports/dashboard.html" in dash_html

    loaded = json.loads(sum_json.read_text(encoding="utf-8"))
    assert loaded["dynamic_meta_rounds"] == 2
    assert len(loaded["round_history"]) == 2
    assert len(loaded["leaders"]) == 2
    assert {row["leader"] for row in loaded["leaders"]} == {"OP18-060", "OP18-021"}
    for row in loaded["leaders"]:
        assert row["dashboard_rel_path"] == f"leaders/{row['leader']}/reports/dashboard.html"

    # Cross-leader H2H matrix has real games and exact symmetric complements
    h2h = {(e["row_leader"], e["col_leader"]): e for e in loaded["head_to_head"]}
    assert ("OP18-060", "OP18-021") in h2h
    assert ("OP18-021", "OP18-060") in h2h
    ab = h2h[("OP18-060", "OP18-021")]
    ba = h2h[("OP18-021", "OP18-060")]
    assert ab["games"] > 0
    assert ba["games"] == ab["games"]
    assert ab["wins"] + ba["wins"] == ab["games"]
    assert math.isclose(ab["wr"] + ba["wr"], 1.0, rel_tol=1e-9, abs_tol=1e-9)

    # Round 1 meta actually incorporated round 0 champions
    state = json.loads((work_dir / "multi_state.json").read_text(encoding="utf-8"))
    r0_next_meta = state["rounds"][0]["next_meta"]
    assert any(opp["cards"] is not None for opp in r0_next_meta)

    # Resume is idempotent (skips finished rounds & H2H cleanly)
    orch2 = MultiLeaderOrchestrator(cfg, max_screen_cards=4, h2h_seeds=2)
    summary2 = orch2.run()
    assert summary2["head_to_head"] == summary["head_to_head"]
    assert [r["champion_id"] for r in summary2["leaders"]] == [
        r["champion_id"] for r in summary["leaders"]
    ]
