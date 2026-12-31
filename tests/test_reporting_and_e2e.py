"""End-to-end tiny-budget co-evolution test on OP18-060, resume check, and Colab notebook validation."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import nbformat

from optcg_opt.coevolution import CoEvolutionOrchestrator
from optcg_opt.config import (
    MetaOpponent,
    PPOLoRAConfig,
    PresetConfig,
    RunConfig,
)
from optcg_opt.legality import CardCatalog, Deck, DeckValidator

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / ".cache" / "artifacts"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "OPTCG_Deck_Optimizer_Colab.ipynb"


def test_colab_notebook_is_valid_nbformat_and_python_syntax():
    assert NOTEBOOK_PATH.is_file()
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 5
    for idx, cell in enumerate(code_cells):
        ast.parse(cell.source, filename=f"colab_cell_{idx}.py")


def test_tiny_end_to_end_coevolution_op18_060_and_resume(tmp_path: Path):
    work_dir = tmp_path / "e2e_run"
    preset = PresetConfig(
        name="tiny-e2e",
        description="Tiny end-to-end verification preset",
        screen_seeds=1,
        screen_top_k=4,
        population_size=4,
        elites=2,
        generations_stage1=1,
        generations_stage3=1,
        halving_seeds=[1, 1],
        coevolution_cycles=1,
        ppo=PPOLoRAConfig(
            rank=16,
            alpha=32.0,
            iterations=1,
            decisions_per_iter=64,
            minibatch=32,
            microbatch=16,
            ppo_epochs=1,
            eval_seeds=2,
            league_prob=0.5,
            top_decks_k=2,
            games_per_batch=4,
        ),
        polish_max_steps=1,
        polish_seeds=1,
        heldout_seeds=2,
        ablation_seeds=1,
        ablation_top_n=2,
        trace_count=2,
    )
    meta = [
        MetaOpponent(id="OP13-004#0", name="Sabo (R/B)", leader="OP13-004", weight=0.6),
        MetaOpponent(id="OP18-021#0", name="Franky (G/P)", leader="OP18-021", weight=0.4),
    ]
    cfg = RunConfig(
        leader="OP18-060",
        preset=preset,
        work_dir=work_dir,
        artifacts_dir=ARTIFACTS,
        meta_opponents=meta,
        include_mirror=True,
        mirror_weight=0.15,
        seed=7,
        workers=2,
        batch_size=16,
        device="cpu",
    )
    orch = CoEvolutionOrchestrator(cfg, max_screen_cards=4)
    summary = orch.run()

    # Verify champion deck legality
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    validator = DeckValidator(cat)
    reports = work_dir / "reports"
    deck_txt = (reports / "champion_deck.txt").read_text(encoding="utf-8")
    champ = Deck.from_sim_text(deck_txt)
    assert champ.leader == "OP18-060"
    assert validator.validate(champ) == []

    # Verify all deliverables exist and are non-empty (including interactive dashboard.html)
    for fname in (
        "champion_deck.txt",
        "matchup_matrix.csv",
        "card_attribution.csv",
        "evolution_curve.png",
        "card_slot_heatmap.png",
        "human_vs_ai_diff.png",
        "summary.md",
        "summary.json",
        "dashboard.html",
    ):
        p = reports / fname
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty report file: {p}"

    assert summary["report_paths"]["dashboard_html"] == str(reports / "dashboard.html")
    dash_html = (reports / "dashboard.html").read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in dash_html
    for forbidden_cdn in ("cdn.jsdelivr", "cdnjs.", "fonts.googleapis", "unpkg.com", "<script src="):
        assert forbidden_cdn not in dash_html.lower()
    assert summary["format_name"] == "standard"
    assert summary["objective"] == "weighted"
    assert summary["search_mode"] == "hybrid_bandit"

    # Verify replay JSONL format (v2 header + p1/p2CustomDeck + actions)
    replay_files = sorted((reports / "replays").glob("*.jsonl"))
    assert len(replay_files) >= 1
    for rf in replay_files:
        lines = [json.loads(line) for line in rf.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) >= 2
        header = lines[0]
        assert header["kind"] == "header" and header["version"] == 2
        cfg_h = header["config"]
        assert "p1CustomDeck" in cfg_h or "p2CustomDeck" in cfg_h
        assert lines[1]["kind"] == "decision" and "actionId" in lines[1]

    # Verify checkpoint resume is idempotent and skips completed stages cleanly
    orch2 = CoEvolutionOrchestrator(cfg, max_screen_cards=4)
    summary2 = orch2.run()
    assert summary2["champion_id"] == summary["champion_id"]
    assert summary2["heldout_wr"] == summary["heldout_wr"]
    assert summary2["report_paths"]["dashboard_html"] == summary["report_paths"]["dashboard_html"]
