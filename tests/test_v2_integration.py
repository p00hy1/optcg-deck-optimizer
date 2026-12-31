"""Integration tests for v2 orchestrator deepening, blind validation, CLI flags, and reporting."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from optcg_opt import cli
from optcg_opt.coevolution import CoEvolutionOrchestrator, _load_seed_from_run
from optcg_opt.config import (
    MetaOpponent,
    PPOLoRAConfig,
    PresetConfig,
    RunConfig,
)
from optcg_opt.legality import CardCatalog
from optcg_opt.reporting import generate_all_reports

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / ".cache" / "artifacts"


def _tiny_v2_preset() -> PresetConfig:
    return PresetConfig(
        name="tiny-v2",
        description="Tiny v2 integration preset",
        screen_seeds=1,
        screen_top_k=3,
        population_size=4,
        elites=2,
        generations_stage1=1,
        generations_stage3=1,
        halving_seeds=[1],
        coevolution_cycles=1,
        ppo=PPOLoRAConfig(
            rank=16,
            alpha=32.0,
            iterations=1,
            decisions_per_iter=32,
            minibatch=16,
            microbatch=16,
            ppo_epochs=1,
            eval_seeds=1,
            league_prob=0.5,
            top_decks_k=2,
            games_per_batch=4,
        ),
        polish_max_steps=0,
        polish_seeds=1,
        heldout_seeds=2,
        ablation_seeds=1,
        ablation_top_n=2,
        trace_count=1,
    )


def _tiny_meta() -> list[MetaOpponent]:
    return [
        MetaOpponent(id="OP13-004#0", name="Sabo (R/B)", leader="OP13-004", weight=0.6),
        MetaOpponent(id="OP18-021#0", name="Franky (G/P)", leader="OP18-021", weight=0.4),
    ]


def test_v2_end_to_end_and_cross_run_deepening(tmp_path: Path) -> None:
    preset = _tiny_v2_preset()
    meta = _tiny_meta()

    run1_dir = tmp_path / "run1"
    cfg1 = RunConfig(
        leader="OP18-060",
        preset=preset,
        work_dir=run1_dir,
        artifacts_dir=ARTIFACTS,
        meta_opponents=meta,
        include_mirror=True,
        mirror_weight=0.15,
        seed=11,
        workers=1,
        batch_size=16,
        device="cpu",
        objective="robust_core",
        cvar_k=3,
        consistency_penalty=0.015,
        multi_variant_opponents=True,
        train_variants_per_opp=4,
        blind_variants_per_opp=3,
        counter_adapt_top_k=0,
    )
    orch1 = CoEvolutionOrchestrator(cfg1, max_screen_cards=3, record_live_replays=False)
    sum1 = orch1.run()

    assert sum1["objective"] == "robust_core"
    assert sum1["cvar_k"] == 3
    assert sum1["consistency_penalty"] == 0.015
    assert sum1["resumed_from"] is None

    reports1 = run1_dir / "reports"
    rep_sum1 = json.loads((reports1 / "summary.json").read_text(encoding="utf-8"))
    assert rep_sum1["objective"] == "robust_core"

    # Train vs Blind generalization gap populated because OP13-004 and OP18-021 have disjoint lists
    tvb = rep_sum1["train_vs_blind"]
    assert isinstance(tvb, dict)
    assert sum1["train_vs_blind"] == tvb
    assert tvb["train_games"] > 0 and tvb["blind_games"] > 0
    assert abs((tvb["train_wr"] - tvb["blind_wr"]) - tvb["gap"]) < 1e-9

    # Opponent strength audit reports specialist coverage
    audit = rep_sum1["opponent_audit"]
    assert isinstance(audit, dict)
    assert sum1["opponent_audit"] == audit
    assert audit["total_opponents"] == 3
    assert audit["specialist_count"] == 3
    assert audit["all_specialists"] is True

    # Attribution rows carry role & Chinese role label
    attr_rows = rep_sum1["attribution_rows"]
    assert len(attr_rows) > 0
    for row in attr_rows:
        assert row.get("role") in ("core", "tech", "flex", "weak")
        assert row.get("role_label_zh")

    # Card attribution CSV contains v2 columns
    with (reports1 / "card_attribution.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
    for col in (
        "role_label_zh",
        "positive_matchups",
        "total_matchups",
        "top_matchup",
        "top_matchup_delta",
    ):
        assert col in fieldnames

    md1 = (reports1 / "summary.md").read_text(encoding="utf-8")
    assert "## Train vs Blind Generalization Gap" in md1
    assert "## Opponent Strength Audit" in md1

    # Run 2: cross-run deepening from run1_dir without re-running screening
    run2_dir = tmp_path / "run2_deepen"
    cfg2 = RunConfig(
        leader="OP18-060",
        preset=preset,
        work_dir=run2_dir,
        artifacts_dir=ARTIFACTS,
        meta_opponents=meta,
        include_mirror=True,
        mirror_weight=0.15,
        seed=23,
        workers=1,
        batch_size=16,
        device="cpu",
        objective="robust_core",
        multi_variant_opponents=True,
        resume_from=run1_dir,
        rerun_screening_on_deepen=False,
        counter_adapt_top_k=0,
    )
    orch2 = CoEvolutionOrchestrator(cfg2, max_screen_cards=3, record_live_replays=False)
    sum2 = orch2.run()

    assert sum2["resumed_from"] == str(run1_dir)
    rep_sum2 = json.loads((run2_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    assert rep_sum2["resumed_from"] == str(run1_dir)
    assert str(run1_dir) in (run2_dir / "reports" / "summary.md").read_text(encoding="utf-8")

    # Verify screening priors & seeded Stage 1 GA elites were inherited
    s1_screen_1 = json.loads((run1_dir / "checkpoints" / "stage1_screening.json").read_text(encoding="utf-8"))
    s1_screen_2 = json.loads((run2_dir / "checkpoints" / "stage1_screening.json").read_text(encoding="utf-8"))
    assert s1_screen_2 == s1_screen_1

    s1_ga_2 = json.loads((run2_dir / "checkpoints" / "stage1_ga.json").read_text(encoding="utf-8"))
    assert s1_ga_2.get("seeded_from") == str(run1_dir)
    assert s1_ga_2["completed_generations"] == preset.generations_stage1

    # If Run 1 promoted an adapter, verify Run 2 copied it into inherited_adapter.json
    if sum1.get("promoted_adapter_path"):
        inherited = run2_dir / "checkpoints" / "inherited_adapter.json"
        assert inherited.is_file()
        assert inherited.read_bytes() == Path(sum1["promoted_adapter_path"]).read_bytes()


def test_load_seed_from_run_priority_and_adapter_inheritance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_run = tmp_path / "src_run"
    src_ckpt = src_run / "checkpoints"
    src_ckpt.mkdir(parents=True)

    d_pol = {"leader": "OP18-060", "cards": {"OP18-093": 50}}
    d_s1 = {"leader": "OP18-060", "cards": {"OP18-064": 4, "OP18-093": 46}}
    d_c0 = {"leader": "OP18-060", "cards": {"OP18-084": 4, "OP18-093": 46}}
    d_c1 = {"leader": "OP18-060", "cards": {"OP18-084": 4, "OP18-064": 4, "OP18-093": 42}}

    # Fallback: polish.json
    polish_path = src_ckpt / "polish.json"
    polish_path.write_text(json.dumps({"champion": d_pol}), encoding="utf-8")
    elites, best, _, _, _, _ = _load_seed_from_run(src_ckpt)
    assert elites == [d_pol] and best == d_pol

    # When polish.json exists alongside stage1_ga.json, polish champion is preserved first (deduplicated)
    (src_ckpt / "stage1_ga.json").write_text(
        json.dumps({"elites": [d_s1, d_pol], "best_deck": d_s1, "best_wr": 0.55, "history": [{"gen": 0}]}),
        encoding="utf-8",
    )
    elites, best, wr, _, hist, _ = _load_seed_from_run(src_ckpt)
    assert elites == [d_pol, d_s1] and best == d_pol and wr == 0.55 and len(hist) == 1

    # Without polish.json, stage1_ga.json is used directly (d_pol stays in place, not promoted)
    polish_path.unlink()
    elites, best, wr, _, hist, _ = _load_seed_from_run(src_ckpt)
    assert elites == [d_s1, d_pol] and best == d_s1 and wr == 0.55 and len(hist) == 1

    # Override with stage3_ga_c0 and prefer higher cycle stage3_ga_c1
    (src_ckpt / "stage3_ga_c0.json").write_text(
        json.dumps({"elites": [d_c0], "best_deck": d_c0, "best_wr": 0.58}),
        encoding="utf-8",
    )
    (src_ckpt / "stage3_ga_c1.json").write_text(
        json.dumps({"elites": [d_c1], "best_deck": d_c1, "best_wr": 0.62}),
        encoding="utf-8",
    )
    elites, best, wr, _, _, _ = _load_seed_from_run(src_ckpt)
    assert elites == [d_c1] and best == d_c1 and wr == 0.62

    # With polish.json alongside stage3_ga_c1.json, polish champion is prepended and set as best_deck
    polish_path.write_text(json.dumps({"champion": d_pol}), encoding="utf-8")
    elites, best, wr, _, _, _ = _load_seed_from_run(src_ckpt)
    assert elites == [d_pol, d_c1] and best == d_pol and wr == 0.62
    polish_path.unlink()

    # Use a real legal community deck in stage3_ga_c1 for screening-reuse seeding check
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    legal_deck = cat.default_community_deck("OP18-060")
    assert legal_deck is not None
    d_legal = {"leader": legal_deck.leader, "cards": dict(legal_deck.cards)}
    (src_ckpt / "stage3_ga_c1.json").write_text(
        json.dumps({"elites": [d_legal], "best_deck": d_legal, "best_wr": 0.62}),
        encoding="utf-8",
    )

    # Verify adapter copy path runs in CoEvolutionOrchestrator.run() without touching Rust
    fake_adapter = src_ckpt / "scorer-adapter-op18-060.json"
    fake_adapter.write_text('{"adapter":"ok"}\n', encoding="utf-8")
    (src_ckpt / "pipeline_state.json").write_text(
        json.dumps({"leader": "OP18-060", "promoted_adapter_path": str(fake_adapter)}),
        encoding="utf-8",
    )
    (src_ckpt / "stage1_screening.json").write_text(
        json.dumps({"scores": {}, "ranked": [], "anchor": d_legal}), encoding="utf-8"
    )

    class _StopAfterDeepen(RuntimeError):
        pass

    def _boom_env(*_args: Any, **_kwargs: Any) -> Any:
        raise _StopAfterDeepen()

    monkeypatch.setattr("optcg_opt.coevolution.NativeRustEnv", _boom_env)

    dst_run = tmp_path / "dst_run"
    cfg = RunConfig(
        leader="OP18-060",
        preset=_tiny_v2_preset(),
        work_dir=dst_run,
        artifacts_dir=ARTIFACTS,
        meta_opponents=_tiny_meta(),
        resume_from=src_run,
        rerun_screening_on_deepen=False,
        device="cpu",
    )
    with pytest.raises(_StopAfterDeepen):
        CoEvolutionOrchestrator(cfg, max_screen_cards=3).run()

    dst_state = json.loads((dst_run / "checkpoints" / "pipeline_state.json").read_text(encoding="utf-8"))
    inherited = dst_run / "checkpoints" / "inherited_adapter.json"
    assert inherited.is_file() and inherited.read_text(encoding="utf-8") == '{"adapter":"ok"}\n'
    assert dst_state["promoted_adapter_path"] == str(inherited)
    assert dst_state["seeded_from"] == str(src_run)
    assert (dst_run / "checkpoints" / "stage1_screening.json").is_file()
    dst_s1 = json.loads((dst_run / "checkpoints" / "stage1_ga.json").read_text(encoding="utf-8"))
    assert dst_s1["elites"] == [d_legal]
    assert len(dst_s1["population"]) == _tiny_v2_preset().population_size

    # With rerun_screening_on_deepen=True, screening and stage1_ga are NOT pre-populated,
    # and inherited_seeds.json is persisted before pipeline_state.json
    dst_rerun = tmp_path / "dst_rerun"
    cfg_rerun = RunConfig(
        leader="OP18-060",
        preset=_tiny_v2_preset(),
        work_dir=dst_rerun,
        artifacts_dir=ARTIFACTS,
        meta_opponents=_tiny_meta(),
        resume_from=src_run,
        rerun_screening_on_deepen=True,
        device="cpu",
    )
    with pytest.raises(_StopAfterDeepen):
        CoEvolutionOrchestrator(cfg_rerun, max_screen_cards=3).run()
    assert not (dst_rerun / "checkpoints" / "stage1_screening.json").exists()
    assert not (dst_rerun / "checkpoints" / "stage1_ga.json").exists()
    assert (dst_rerun / "checkpoints" / "inherited_adapter.json").is_file()
    inh_seeds = json.loads((dst_rerun / "checkpoints" / "inherited_seeds.json").read_text(encoding="utf-8"))
    assert inh_seeds["decks"] == [d_legal]


def test_resume_from_guards_and_manifest_model_release(tmp_path: Path) -> None:
    # 1. Missing resume_from raises FileNotFoundError
    missing_dir = tmp_path / "does_not_exist"
    cfg_missing = RunConfig(
        leader="OP18-060",
        preset=_tiny_v2_preset(),
        work_dir=tmp_path / "dst_missing",
        artifacts_dir=ARTIFACTS,
        meta_opponents=_tiny_meta(),
        resume_from=missing_dir,
        device="cpu",
    )
    with pytest.raises(FileNotFoundError):
        CoEvolutionOrchestrator(cfg_missing, max_screen_cards=3).run()

    # 2. Cross-leader resume_from raises ValueError
    other_run = tmp_path / "other_leader_run"
    other_ckpt = other_run / "checkpoints"
    other_ckpt.mkdir(parents=True)
    (other_ckpt / "pipeline_state.json").write_text(
        json.dumps({"leader": "OP13-004"}), encoding="utf-8"
    )
    cfg_cross = RunConfig(
        leader="OP18-060",
        preset=_tiny_v2_preset(),
        work_dir=tmp_path / "dst_cross",
        artifacts_dir=ARTIFACTS,
        meta_opponents=_tiny_meta(),
        resume_from=other_run,
        device="cpu",
    )
    with pytest.raises(ValueError, match="Cross-leader"):
        CoEvolutionOrchestrator(cfg_cross, max_screen_cards=3).run()

    # 3. CoEvolutionOrchestrator resolves model_release from manifest.json["modelRelease"]
    fake_art = tmp_path / "fake_artifacts"
    (fake_art / "models" / "model-v99-ppo").mkdir(parents=True)
    (fake_art / "models" / "model-v99-ppo" / "scorer-model.json").write_text("{}", encoding="utf-8")
    (fake_art / "legality-catalog.json").write_bytes((ARTIFACTS / "legality-catalog.json").read_bytes())
    (fake_art / "manifest.json").write_text(
        json.dumps({"modelRelease": "model-v99-ppo"}), encoding="utf-8"
    )
    cfg_rel = RunConfig(
        leader="OP18-060",
        preset=_tiny_v2_preset(),
        work_dir=tmp_path / "dst_rel",
        artifacts_dir=fake_art,
        meta_opponents=_tiny_meta(),
        device="cpu",
    )
    orch = CoEvolutionOrchestrator(cfg_rel, max_screen_cards=3)
    assert orch.model_release == "model-v99-ppo"
    assert orch.base_pack_path == fake_art / "models" / "model-v99-ppo" / "scorer-model.json"
    assert orch.adapters_dir == fake_art / "models" / "model-v99-ppo"


def test_reporting_empty_history_emits_no_legend_warning(tmp_path: Path) -> None:
    import warnings

    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None

    validation = {
        "champion": {
            "weighted_wr": 0.5,
            "weighted_se": 0.02,
            "ci95_low": 0.46,
            "ci95_high": 0.54,
            "total_games": 10,
            "total_truncated": 0,
            "per_matchup": [],
        },
        "human_baseline": None,
        "replays": [],
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        generate_all_reports(
            reports_dir=tmp_path / "reports_no_hist",
            leader_id="OP18-060",
            preset_name="tiny",
            champion=deck,
            catalog=cat,
            validation=validation,
            attribution_rows=[],
            human_diff={"has_human_baseline": False, "diff_rows": []},
            history=[],
            ppo_cycles=[],
            polish_log=[],
            promoted_adapter=None,
        )
    legend_warnings = [
        w for w in caught if issubclass(w.category, UserWarning) and "No artists with labels" in str(w.message)
    ]
    assert legend_warnings == []


def test_cli_v2_flags_and_upstream_subcommands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, Any] = {}

    class _FakeOrch:
        def __init__(self, cfg: Any) -> None:
            captured["cfg"] = cfg

        def run(self) -> dict[str, Any]:
            return {"ok": True}

    monkeypatch.setattr(cli, "CoEvolutionOrchestrator", _FakeOrch)
    monkeypatch.setattr(cli, "MultiLeaderOrchestrator", _FakeOrch)

    work_dir = tmp_path / "work"
    resume_dir = tmp_path / "prev_run"
    cli.main(
        [
            "run",
            "--leader",
            "OP18-060",
            "--work-dir",
            str(work_dir),
            "--artifacts-dir",
            str(ARTIFACTS),
            "--max-unique-cards",
            "16",
            "--min-copies-per-card",
            "2",
            "--cvar-k",
            "4",
            "--consistency-penalty",
            "0.02",
            "--no-multi-variant",
            "--use-compile",
            "--resume-from",
            str(resume_dir),
            "--rerun-screening",
            "--counter-adapt-top-k",
            "3",
        ]
    )
    cfg = captured["cfg"]
    assert cfg.objective == "robust_core"
    assert cfg.cvar_k == 4
    assert cfg.consistency_penalty == 0.02
    assert cfg.multi_variant_opponents is False
    assert cfg.use_compile is True
    assert cfg.resume_from == resume_dir.resolve()
    assert cfg.rerun_screening_on_deepen is True
    assert cfg.counter_adapt_top_k == 3
    assert cfg.constraints.max_unique_cards == 16
    assert cfg.constraints.min_copies_per_card == 2

    # Also verify run-multi forwards v2 flags
    cli.main(
        [
            "run-multi",
            "--leaders",
            "OP18-060,OP18-021",
            "--work-dir",
            str(work_dir),
            "--artifacts-dir",
            str(ARTIFACTS),
            "--objective",
            "robust_core",
            "--max-unique-cards",
            "14",
            "--min-copies-per-card",
            "3",
            "--resume-from",
            str(resume_dir),
        ]
    )
    mcfg = captured["cfg"]
    assert mcfg.objective == "robust_core"
    assert mcfg.constraints.max_unique_cards == 14
    assert mcfg.constraints.min_copies_per_card == 3
    assert mcfg.resume_from == resume_dir.resolve()

    # Upstream subcommands print valid JSON
    capsys.readouterr()
    monkeypatch.setattr(
        cli,
        "check_upstream_status",
        lambda art_dir: {"ok": True, "artifacts_dir": str(art_dir), "has_engine_update": False},
    )
    cli.main(["check-upstream", "--artifacts-dir", str(ARTIFACTS)])
    out_check = json.loads(capsys.readouterr().out)
    assert out_check["ok"] is True
    assert out_check["artifacts_dir"] == str(ARTIFACTS.resolve())

    def _fake_sync(
        art_dir: Path,
        src_dir: Path,
        *,
        target_sha: str | None = None,
        target_model_release: str | None = None,
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "artifacts_dir": str(art_dir),
            "open_optcg_dir": str(src_dir),
            "target_sha": target_sha,
            "target_model_release": target_model_release,
        }

    monkeypatch.setattr(cli, "safe_sync_upstream", _fake_sync)
    open_dir = tmp_path / "open-optcg"
    cli.main(
        [
            "sync-upstream",
            "--artifacts-dir",
            str(ARTIFACTS),
            "--open-optcg-dir",
            str(open_dir),
            "--target-sha",
            "abc123",
            "--target-model-release",
            "model-v75-ppo",
        ]
    )
    out_sync = json.loads(capsys.readouterr().out)
    assert out_sync["ok"] is True
    assert out_sync["target_sha"] == "abc123"
    assert out_sync["target_model_release"] == "model-v75-ppo"


def test_reporting_v2_sections_and_csv_columns(tmp_path: Path) -> None:
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None

    validation = {
        "champion": {
            "weighted_wr": 0.56,
            "weighted_se": 0.03,
            "ci95_low": 0.50,
            "ci95_high": 0.62,
            "total_games": 40,
            "total_truncated": 0,
            "per_matchup": [],
        },
        "train_vs_blind": {
            "train_wr": 0.60,
            "blind_wr": 0.56,
            "gap": 0.04,
            "train_games": 40,
            "blind_games": 40,
        },
        "opponent_audit": {
            "specialist_count": 2,
            "total_opponents": 2,
            "all_specialists": True,
            "rows": [
                {
                    "opponent_id": "OP13-004#0",
                    "opponent_name": "Sabo",
                    "leader": "OP13-004",
                    "weight": 0.6,
                    "has_specialist": True,
                    "champ_wr": 0.55,
                    "human_wr": 0.52,
                    "games": 24,
                    "status": "ok",
                }
            ],
        },
        "counter_adaptation": {
            "tested": 1,
            "rows": [
                {
                    "opponent_id": "OP13-004#0",
                    "opponent_name": "Sabo",
                    "leader": "OP13-004",
                    "before_wr": 0.55,
                    "after_wr": 0.49,
                    "delta_wr": -0.06,
                    "games": 16,
                }
            ],
        },
        "replays": [],
    }
    attr_rows = [
        {
            "card_id": "OP18-093",
            "name": "Test Card",
            "category": "Character",
            "cost": 5,
            "counter": 1000,
            "copies": 4,
            "role": "tech",
            "role_label_zh": "特定對局 Tech",
            "ablation_replacement": "OP18-064",
            "ablation_delta_wr": 0.03,
            "ablation_se": 0.01,
            "ablation_z": 3.0,
            "positive_matchups": 1,
            "total_matchups": 3,
            "top_matchup": "Sabo",
            "top_matchup_delta": 0.08,
            "opening_games": 10,
            "opening_wr": 0.6,
            "drawn_games": 20,
            "drawn_wr": 0.55,
            "played_games": 12,
            "played_wr": 0.58,
            "play_rate": 0.3,
        }
    ]
    out = generate_all_reports(
        reports_dir=tmp_path / "reports",
        leader_id="OP18-060",
        preset_name="tiny",
        champion=deck,
        catalog=cat,
        validation=validation,
        attribution_rows=attr_rows,
        human_diff={"has_human_baseline": True, "overlap_pct": 1.0, "diff_rows": []},
        history=[],
        ppo_cycles=[],
        polish_log=[],
        promoted_adapter=None,
        objective="robust_core",
        cvar_k=3,
        consistency_penalty=0.015,
        resumed_from="/tmp/old_run",
    )
    md = Path(out["summary_md"]).read_text(encoding="utf-8")
    assert "## Train vs Blind Generalization Gap" in md
    assert "## Opponent Strength Audit" in md
    assert "## Counter-Adaptation Stress Test" in md
    assert "特定對局 Tech" in md
    assert "1/3" in md
    assert "Sabo (+8.0%)" in md
    assert "/tmp/old_run" in md

    with Path(out["card_attribution_csv"]).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["role_label_zh"] == "特定對局 Tech"
    assert rows[0]["positive_matchups"] == "1"
    assert rows[0]["total_matchups"] == "3"
    assert rows[0]["top_matchup"] == "Sabo"
    assert float(rows[0]["top_matchup_delta"]) == pytest.approx(0.08)
