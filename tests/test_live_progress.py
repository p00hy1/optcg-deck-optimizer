"""Unit and integration tests for live progress tracking and replay timeline parsing."""

from __future__ import annotations

import json
import time
from pathlib import Path

from optcg_opt.config import MetaOpponent
from optcg_opt.env import NativeRustEnv
from optcg_opt.evaluator import CapturedTrace, EvalResult, MatchupStats, format_replay_jsonl
from optcg_opt.legality import CardCatalog, Deck
from optcg_opt.live_progress import LiveProgressTracker, parse_replay_timeline

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / ".cache" / "artifacts"


def test_live_progress_tracker_stages_rates_deck_and_pruning(tmp_path: Path):
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    human = cat.default_community_deck("OP18-060")
    assert human is not None

    # Create a slightly modified deck so diff_vs_human captures changes
    alt_cards = dict(human.cards)
    alt_cards["OP18-093"] = alt_cards.get("OP18-093", 0) + 1
    first_drop = next(k for k in sorted(alt_cards) if k != "OP18-093" and alt_cards[k] > 0)
    alt_cards[first_drop] -= 1
    if alt_cards[first_drop] <= 0:
        del alt_cards[first_drop]
    cand = Deck(leader="OP18-060", cards=alt_cards)

    ckpt_dir = tmp_path / "checkpoints"
    tracker = LiveProgressTracker(
        ckpt_dir,
        "OP18-060",
        cat,
        human_deck=human,
        write_interval_s=0.05,
        max_live_replays=2,
    )
    tracker.start_stage("stage1_ga", "Stage 1 演化", stage_games_total=100, detail="gen 1")
    time.sleep(0.06)
    tracker.on_games_delta(25, 25, 100)
    tracker.flush(force=True)

    raw = json.loads(tracker.status_path.read_text(encoding="utf-8"))
    assert raw["stage_id"] == "stage1_ga"
    assert raw["total_games_done"] == 25
    assert raw["stage_games_done"] == 25
    assert raw["stage_games_total"] == 100
    assert raw["stage_pct"] == 25.0
    assert raw["games_per_sec"] > 0
    assert raw["stage_eta_s"] is not None and raw["stage_eta_s"] >= 0

    eval_res = EvalResult(
        deck=cand,
        weighted_wr=0.58,
        weighted_se=0.03,
        ci95_low=0.52,
        ci95_high=0.64,
        total_games=40,
        total_truncated=0,
        per_matchup=[
            MatchupStats("OP09-042#0", "Buggy (U)", 0.6, False, games=24, wins=15, p1_games=12, p1_wins=9, p2_games=12, p2_wins=6),
            MatchupStats("MIRROR:OP18-060", "Mirror", 0.4, True, games=16, wins=8, p1_games=8, p1_wins=4, p2_games=8, p2_wins=4),
        ],
    )
    tracker.update_leading_deck(cand, eval_res, stage="stage1_ga", gen=1)
    raw = json.loads(tracker.status_path.read_text(encoding="utf-8"))
    ld = raw["leading_deck"]
    assert ld["weighted_wr"] == 0.58
    assert ld["diff_vs_human"]["has_baseline"] is True
    assert ld["per_matchup"][0]["opponent_name"] == "Buggy (U)"
    assert ld["diff_vs_human"]["changed"] or ld["diff_vs_human"]["added"] or ld["diff_vs_human"]["removed"]

    # Record 3 replays; cap=2 must prune the oldest file on disk
    for i in range(3):
        tr = CapturedTrace(
            filename=f"OP18-060_OP09-042_p1_win_{i}.jsonl",
            opponent_id="OP09-042#0",
            opponent_name="Buggy (U)",
            cand_seat="p1",
            won=True,
            turns=8 + i,
            jsonl_text='{"kind":"header","version":2,"config":{},"scorer":{"seat":"p1","won":true}}\n',
        )
        tracker.record_live_replay(tr, stage=f"s1_g{i + 1}", label=f"Gen {i + 1}")

    raw = json.loads(tracker.status_path.read_text(encoding="utf-8"))
    assert len(raw["live_replays"]) == 2
    assert raw["live_replays"][0]["stage"] == "s1_g3"
    assert sorted(p.name for p in tracker.replays_dir.glob("*.jsonl")) == sorted(
        r["filename"] for r in raw["live_replays"]
    )

    tracker.finish()
    raw = json.loads(tracker.status_path.read_text(encoding="utf-8"))
    assert raw["finished"] is True
    assert raw["stage_pct"] == 100.0
    assert raw["stage_eta_s"] == 0.0


def test_parse_replay_timeline_real_rust_game():
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    assets = json.loads((ARTIFACTS / "compact-assets.json").read_text(encoding="utf-8"))
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None
    opp = MetaOpponent(id="OP09-042#0", name="Buggy (U)", leader="OP09-042", weight=1.0)

    with NativeRustEnv(
        ARTIFACTS / "libopen_optcg_native.so",
        ARTIFACTS / "mechanics-bundle.json",
        ARTIFACTS / "compact-assets.json",
        workers=1,
    ) as env:
        res = env.reset(
            [
                {
                    "id": 1,
                    "seed": "timeline-test-1",
                    "startingPlayer": "p1",
                    "record": True,
                    "p1": deck.short_id(),
                    "p1Deck": deck.to_deck_asset("tl"),
                    "p2": opp.id,
                }
            ]
        )[0]
        while not res["done"]:
            res = env.step_fast({1: 0})[0]

    jsonl_text = format_replay_jsonl(
        cand_deck=deck,
        opp=opp,
        cand_seat="p1",
        seed="timeline-test-1",
        winner=res["winner"],
        raw_trace=res["trace"],
    )
    tl = parse_replay_timeline(jsonl_text, cat, assets["decks"])
    assert "Saint Gunko" in tl["meta"]["p1_leader"]
    assert "Buggy" in tl["meta"]["p2_leader"]
    assert tl["meta"]["total_decisions"] > 0
    assert len(tl["turns"]) > 0
    all_texts = [a["text"] for t in tl["turns"] for a in t["actions"]]
    assert any("OP18-" in txt or "OP09-" in txt for txt in all_texts)
    assert any(
        any(tok in txt for tok in ("打出", "攻擊", "過回合", "保留起手", "不阻擋", "不反擊"))
        for txt in all_texts
    )
    assert not any("p1-card-" in txt or "p2-card-" in txt for txt in all_texts)


def test_live_progress_unit_mode_and_stale_checkpoint_invalidation(tmp_path: Path):
    from optcg_opt.coevolution import _downstream_after_stage, _invalidate_stale_checkpoints

    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    ckpt_dir = tmp_path / "checkpoints"
    tracker = LiveProgressTracker(ckpt_dir, "OP18-060", cat, write_interval_s=0.01)
    tracker.start_stage("stage2_ppo", "Stage 2 PPO LoRA", stage_games_total=None, detail="init")
    time.sleep(0.05)
    tracker.set_stage_progress(25, 100, delta_games=3, detail="iter 1/2", force=True)
    raw = json.loads(tracker.status_path.read_text(encoding="utf-8"))
    assert raw["stage_pct"] == 25.0
    assert raw["total_games_done"] == 3
    assert raw["stage_games_done"] == 3
    assert raw["games_per_sec"] > 0
    assert raw["stage_eta_s"] is not None and raw["stage_eta_s"] > 0

    # Zero delta_games updates unit progress without double-counting games
    tracker.set_stage_progress(50, 100, delta_games=0, detail="iter 1/2 done", force=True)
    raw2 = json.loads(tracker.status_path.read_text(encoding="utf-8"))
    assert raw2["stage_pct"] == 50.0
    assert raw2["total_games_done"] == 3

    # start_stage clears unit mode
    tracker.start_stage("stage3_ga", "Stage 3 GA", stage_games_total=200)
    raw3 = json.loads(tracker.status_path.read_text(encoding="utf-8"))
    assert raw3["stage_pct"] == 0.0

    # Stale checkpoint invalidation removes downstream files while leaving upstream untouched
    for fname in (
        "stage1_screening.json",
        "stage1_ga.json",
        "stage2_ppo_c0.json",
        "stage3_ga_c0.json",
        "stage2_ppo_c1.json",
        "stage3_ga_c1.json",
        "polish.json",
        "heldout_validation.json",
        "attribution.json",
    ):
        (ckpt_dir / fname).write_text("{}", encoding="utf-8")

    removed = _invalidate_stale_checkpoints(
        ckpt_dir, _downstream_after_stage(ckpt_dir, "stage2_ppo", cycle=1)
    )
    assert set(removed) == {
        "stage3_ga_c1.json",
        "polish.json",
        "heldout_validation.json",
        "attribution.json",
    }
    assert (ckpt_dir / "stage1_screening.json").is_file()
    assert (ckpt_dir / "stage1_ga.json").is_file()
    assert (ckpt_dir / "stage2_ppo_c0.json").is_file()
    assert (ckpt_dir / "stage3_ga_c0.json").is_file()
    assert (ckpt_dir / "stage2_ppo_c1.json").is_file()

