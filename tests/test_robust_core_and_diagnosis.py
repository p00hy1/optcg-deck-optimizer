"""Tests for robust_core objective, GA early elimination, deepened polish, and card diagnosis."""

from __future__ import annotations

import inspect
import math
import random
from pathlib import Path

from optcg_opt.advanced_search import (
    compute_objective_score,
    map_elites_select,
    synergy_package_mutate,
)
from optcg_opt.analysis import (
    AblationAnalyzer,
    AblationEntry,
    build_opponent_strength_audit,
    compare_run_summaries,
    merge_card_attribution,
)
from optcg_opt.config import MetaOpponent
from optcg_opt.evaluator import CardGameStats, EvalResult, MatchupStats
from optcg_opt.legality import CardCatalog, CardInfo, Deck, DeckValidator
from optcg_opt.search import _build_polish_bench, run_coordinate_polish, run_ga_search


def _make_card(
    card_number: str,
    *,
    name: str | None = None,
    category: str = "character",
    colors: tuple[str, ...] = ("Red",),
    types: tuple[str, ...] = ("Straw Hat Crew",),
    cost: int | None = 2,
    counter: int | None = 1000,
    copy_limit: int = 4,
) -> CardInfo:
    return CardInfo(
        card_number=card_number,
        name=name or card_number,
        category=category,
        cost=cost,
        power=3000 if category == "character" else (5000 if category == "leader" else None),
        counter=counter,
        colors=colors,
        types=types,
        attribute="Strike",
        keywords=(),
        don_requirement=0,
        has_trigger=False,
        copy_limit=copy_limit,
        standard_legal=True,
        standard_reason="",
        banned=False,
        event_restricted=False,
        deck_type_restriction="",
        deck_event_cost_limit=None,
        deck_cost_limit=None,
    )


def _make_eval_result(
    deck: Deck,
    weighted_wr: float,
    matchups: list[tuple[str, int, int, bool]],
    *,
    weighted_se: float = 0.01,
    per_game_outcomes: dict[str, int] | None = None,
) -> EvalResult:
    per_matchup = [
        MatchupStats(
            opponent_id=oid,
            opponent_name=oid,
            weight=1.0 / max(1, len(matchups)),
            is_mirror=is_mirror,
            games=games,
            wins=wins,
        )
        for oid, wins, games, is_mirror in matchups
    ]
    return EvalResult(
        deck=deck,
        weighted_wr=weighted_wr,
        weighted_se=weighted_se,
        ci95_low=max(0.0, weighted_wr - 1.96 * weighted_se),
        ci95_high=min(1.0, weighted_wr + 1.96 * weighted_se),
        total_games=sum(g for _, _, g, _ in matchups),
        total_truncated=0,
        per_matchup=per_matchup,
        per_game_outcomes=dict(per_game_outcomes) if per_game_outcomes is not None else {},
    )


def _make_synthetic_catalog(n_cards: int = 40) -> tuple[CardCatalog, DeckValidator]:
    cards: dict[str, CardInfo] = {
        "L-001": _make_card("L-001", category="leader", types=("Alpha",), cost=None, counter=None)
    }
    for i in range(1, n_cards + 1):
        cid = f"OP18-{i:03d}"
        if i <= 15:
            types = ("Alpha",)
        elif i <= 30:
            types = ("Beta",)
        else:
            types = ("?",)
        cards[cid] = _make_card(cid, name=f"Card {i}", types=types, cost=(i % 5) + 1)
    cat = CardCatalog(cards, frozenset(), (), {}, [])
    return cat, DeckValidator(cat)


def test_robust_core_cvar_penalty_cap_and_powerhouse_one_of():
    clean_cards = {f"C-{i:02d}": 4 for i in range(1, 13)}
    clean_cards["C-13"] = 2
    clean_deck = Deck("L-001", clean_cards)

    # Mirror has 0% WR, should be excluded from CVaR when non-mirror matchups exist.
    matchups = [
        ("opp1", 2, 10, False),  # 0.2
        ("opp2", 4, 10, False),  # 0.4
        ("opp3", 6, 10, False),  # 0.6
        ("opp4", 8, 10, False),  # 0.8
        ("mirror", 0, 10, True),  # excluded
        ("unplayed", 0, 0, False),  # excluded
    ]
    clean_res = _make_eval_result(clean_deck, 0.56, matchups)
    # 13 uniques, 0 one-ofs, 1 two-of -> raw_pen = 0.001
    expected_cvar_2 = (0.2 + 0.4) / 2
    expected_clean = 0.75 * 0.56 + 0.25 * expected_cvar_2 - 0.001
    assert math.isclose(
        compute_objective_score(
            clean_res,
            "robust_core",
            0.25,
            cvar_k=2,
            consistency_penalty=0.015,
        ),
        expected_clean,
        rel_tol=1e-9,
    )

    # Only mirrors played -> falls back to all played matchups.
    mirror_only_res = _make_eval_result(
        clean_deck,
        0.50,
        [("mirror1", 3, 10, True), ("mirror2", 5, 10, True)],
    )
    assert math.isclose(
        compute_objective_score(
            mirror_only_res,
            "robust_core",
            0.4,
            cvar_k=1,
            consistency_penalty=0.0,
        ),
        0.6 * 0.50 + 0.4 * 0.30,
        rel_tol=1e-9,
    )

    # Cluttered deck with 10 one-ofs and 20 uniques hits consistency_penalty cap (0.015).
    cluttered_cards = {f"O-{i:02d}": 1 for i in range(1, 11)}
    cluttered_cards.update({f"F-{i:02d}": 4 for i in range(1, 11)})
    cluttered_deck = Deck("L-001", cluttered_cards)
    cluttered_res = _make_eval_result(cluttered_deck, 0.56, matchups)
    # raw_pen = 0.004*10 + 0.0015*(20-14) = 0.049 -> capped at 0.015
    assert math.isclose(
        compute_objective_score(
            cluttered_res,
            "robust_core",
            0.25,
            cvar_k=2,
            consistency_penalty=0.015,
        ),
        0.75 * 0.56 + 0.25 * expected_cvar_2 - 0.015,
        rel_tol=1e-9,
    )

    # Powerhouse 1-of survives when its WR/CVaR gain exceeds the 0.004 penalty; weak 1-of loses.
    one_of_cards = dict(clean_cards)
    one_of_cards["C-13"] = 1
    one_of_cards["TECH-1"] = 1
    one_of_deck = Deck("L-001", one_of_cards)
    # 14 uniques, 2 one-ofs, 0 two-ofs -> pen = 0.008 vs clean 0.001 (delta pen = 0.007)
    powerhouse_res = _make_eval_result(
        one_of_deck,
        0.58,
        [("opp1", 3, 10, False), ("opp2", 5, 10, False), ("opp3", 7, 10, False)],
    )
    baseline_res = _make_eval_result(
        clean_deck,
        0.56,
        [("opp1", 2, 10, False), ("opp2", 4, 10, False), ("opp3", 6, 10, False)],
    )
    filler_one_of_res = _make_eval_result(
        one_of_deck,
        0.56,
        [("opp1", 2, 10, False), ("opp2", 4, 10, False), ("opp3", 6, 10, False)],
    )
    s_base = compute_objective_score(baseline_res, "robust_core", 0.25, cvar_k=2)
    s_power = compute_objective_score(powerhouse_res, "robust_core", 0.25, cvar_k=2)
    s_filler = compute_objective_score(filler_one_of_res, "robust_core", 0.25, cvar_k=2)
    assert s_power > s_base > s_filler

    # map_elites_select honors cvar_k and consistency_penalty under robust_core.
    cat, _ = _make_synthetic_catalog(20)
    elites = map_elites_select(
        [(cluttered_deck, cluttered_res), (clean_deck, clean_res)],
        cat,
        elites=1,
        objective="robust_core",
        minimax_alpha=0.25,
        cvar_k=2,
        consistency_penalty=0.015,
    )
    assert elites[0].fingerprint() == clean_deck.fingerprint()


def test_synergy_package_mutate_discovers_off_trait_sleepers():
    cat, validator = _make_synthetic_catalog(30)
    pool = validator.legal_pool("L-001")
    # Deck is pure Alpha trait; Beta cards are off-trait sleepers.
    base_counts = {f"OP18-{i:03d}": 4 for i in range(1, 13)}
    base_counts["OP18-013"] = 2
    base = Deck("L-001", base_counts)
    assert validator.validate(base) == []

    # Weight one off-trait sleeper heavily to confirm card_weights are respected.
    weights = {c.card_number: 0.2 for c in pool}
    weights["OP18-025"] = 20.0
    rng = random.Random(1234)
    off_trait_hits = 0
    sleeper_hits = 0
    trials = 240
    for _ in range(trials):
        mut = synergy_package_mutate(base, validator, rng, pool, weights)
        assert validator.validate(mut) == []
        added_beta = [cid for cid in mut.cards if cid not in base.cards and "Beta" in cat.cards[cid].types]
        if added_beta:
            off_trait_hits += 1
            if "OP18-025" in added_beta:
                sleeper_hits += 1
    assert 20 <= off_trait_hits <= 110
    assert sleeper_hits > off_trait_hits * 0.5


def test_run_ga_search_robust_core_and_early_elimination():
    _cat, validator = _make_synthetic_catalog(25)
    pool = validator.legal_pool("L-001")
    constraints_deck_1 = {f"OP18-{i:03d}": 4 for i in range(1, 13)}
    constraints_deck_1["OP18-013"] = 2
    seed_decks: list[Deck] = []
    for k in range(8):
        d = dict(constraints_deck_1)
        if k > 0:
            d["OP18-013"] -= 1
            d[f"OP18-{13 + k:03d}"] = 1
        seed_decks.append(Deck("L-001", d))

    # Build a deterministic mock evaluator where top deck is far ahead of non-elites.
    seen_round_sizes: list[int] = []
    top_fp = seed_decks[0].fingerprint()
    second_fp = seed_decks[1].fingerprint()

    class MockGAEvaluator:
        def evaluate_many(self, decks: list[Deck], n_seeds: int, seed_prefix: str, **kwargs) -> list[EvalResult]:
            seen_round_sizes.append(len(decks))
            out: list[EvalResult] = []
            for d in decks:
                fp = d.fingerprint()
                if fp == top_fp:
                    wr, se = 0.85, 0.01
                elif fp == second_fp:
                    wr, se = 0.83, 0.01  # close to top: within 2.5 SE
                else:
                    wr, se = 0.40, 0.01  # far below top: pruned after stage 0
                out.append(
                    _make_eval_result(
                        d,
                        wr,
                        [("opp1", round(wr * 20), 20, False), ("opp2", round(wr * 20), 20, False)],
                        weighted_se=se,
                    )
                )
            return out

    res = run_ga_search(
        stage_name="s1",
        leader_id="L-001",
        evaluator=MockGAEvaluator(),  # type: ignore[arg-type]
        validator=validator,
        card_scores={c.card_number: 0.0 for c in pool},
        population_size=8,
        elites=2,
        generations=1,
        halving_seeds=[4, 8],
        seed_prefix="ga-elim",
        rng_seed=11,
        initial_decks=seed_decks,
        objective="robust_core",
        minimax_alpha=0.25,
        cvar_k=2,
        consistency_penalty=0.015,
    )
    assert res["objective"] == "robust_core"
    # Stage 0 evaluated 8 decks; keep_cap = 4, but decks 2 & 3 are > 2.5 SE behind top -> only elites (2) survive!
    assert seen_round_sizes == [8, 2]

    # Verify early elimination still triggers when SE is 0 via Laplace-smoothed SE floor.
    seen_zero_se: list[int] = []

    class ZeroSEEvaluator:
        def evaluate_many(self, decks: list[Deck], n_seeds: int, seed_prefix: str, **kwargs) -> list[EvalResult]:
            seen_zero_se.append(len(decks))
            return [
                _make_eval_result(
                    d,
                    1.0 if d.fingerprint() == top_fp else 0.0,
                    [("opp1", 10 if d.fingerprint() == top_fp else 0, 10, False)],
                    weighted_se=0.0,
                )
                for d in decks
            ]

    run_ga_search(
        stage_name="s1",
        leader_id="L-001",
        evaluator=ZeroSEEvaluator(),  # type: ignore[arg-type]
        validator=validator,
        card_scores={c.card_number: 0.0 for c in pool},
        population_size=8,
        elites=2,
        generations=1,
        halving_seeds=[4, 8],
        seed_prefix="ga-zero-se",
        rng_seed=11,
        initial_decks=seed_decks,
        objective="robust_core",
    )
    assert seen_zero_se == [8, 2]


def test_polish_bench_expanded_and_robust_core():
    sig = inspect.signature(run_coordinate_polish)
    assert sig.parameters["max_neighbors_per_step"].default == 36

    _cat, validator = _make_synthetic_catalog(60)
    # Leader L-001 has trait Alpha (OP18-001..015). Put OP18-001..012 (4x) + OP18-013 (2x) in deck.
    start_counts = {f"OP18-{i:03d}": 4 for i in range(1, 13)}
    start_counts["OP18-013"] = 2
    start_deck = Deck("L-001", start_counts)
    # Rank generic/Beta cards first (30 of them) so Alpha cards OP18-014..015 are outside top 24.
    ranked_pool = [f"OP18-{i:03d}" for i in range(16, 61)] + ["OP18-014", "OP18-015"]
    legal_pool = validator.legal_pool("L-001")

    bench = _build_polish_bench(start_deck, ranked_pool, validator, legal_pool)
    assert len(bench) <= 32
    assert bench[:24] == ranked_pool[:24]
    # OP18-014 and OP18-015 share Alpha trait with Leader/deck and must be pulled into the trait bonus slots.
    assert "OP18-014" in bench[24:]
    assert "OP18-015" in bench[24:]
    # Generic "?" cards beyond top 24 should NOT be pulled as trait matches.
    assert not any(cid in bench[24:] for cid in [f"OP18-{i:03d}" for i in range(40, 61)])

    seen_batch_sizes: list[int] = []

    class MockPolishEvaluator:
        def evaluate_many(self, decks: list[Deck], n_seeds: int, seed_prefix: str, **kwargs) -> list[EvalResult]:
            seen_batch_sizes.append(len(decks))
            out: list[EvalResult] = []
            for idx, d in enumerate(decks):
                outcomes = {f"opp1|{g}|p1": (1 if (g % 2 == 0) else 0) for g in range(10)}
                out.append(
                    _make_eval_result(
                        d,
                        0.50,
                        [("opp1", 5, 10, False)],
                        per_game_outcomes=outcomes,
                    )
                )
            return out

    final_deck, log = run_coordinate_polish(
        start_deck=start_deck,
        evaluator=MockPolishEvaluator(),  # type: ignore[arg-type]
        validator=validator,
        ranked_pool=ranked_pool,
        max_steps=1,
        polish_seeds=5,
        seed_prefix="polish-test",
        objective="robust_core",
        cvar_k=2,
        consistency_penalty=0.01,
    )
    assert final_deck.fingerprint() == start_deck.fingerprint()
    assert len(log) == 1
    assert log[0]["objective"] == "robust_core"
    assert log[0]["accepted"] is False
    # 1 current + 36 default neighbors
    assert seen_batch_sizes == [37]


def test_ablation_per_opponent_delta_and_role_diagnosis():
    cards = {
        "L-001": _make_card("L-001", category="leader", cost=None, counter=None),
        "C-CORE": _make_card("C-CORE", name="Core Card"),
        "C-TECH": _make_card("C-TECH", name="Tech Card"),
        "C-WEAK": _make_card("C-WEAK", name="Weak Card"),
        "C-FLEX": _make_card("C-FLEX", name="Flex Card"),
        "C-NOAB-4": _make_card("C-NOAB-4", name="Unablated 4"),
        "C-NOAB-1": _make_card("C-NOAB-1", name="Unablated 1"),
        "C-BENCH": _make_card("C-BENCH", name="Bench Card"),
    }
    for i in range(1, 12):
        cards[f"F-{i:02d}"] = _make_card(f"F-{i:02d}")
    cat = CardCatalog(cards, frozenset(), (), {}, [])
    validator = DeckValidator(cat)

    deck_counts = {
        "C-CORE": 4,
        "C-TECH": 2,
        "C-WEAK": 1,
        "C-FLEX": 2,
        "C-NOAB-4": 4,
        "C-NOAB-1": 1,
        **{f"F-{i:02d}": 4 for i in range(1, 10)},
    }
    deck = Deck("L-001", deck_counts)
    assert sum(deck.cards.values()) == 50

    # Verify AblationAnalyzer computes per_opponent_delta from game_key.split("|")[0] with 1 evaluate_many call.
    class MockAblationEvaluator:
        def __init__(self) -> None:
            self.calls = 0

        def evaluate_many(self, decks: list[Deck], total_seeds: int, seed_prefix: str, **kwargs) -> list[EvalResult]:
            self.calls += 1
            results: list[EvalResult] = []
            for d in decks:
                if d.fingerprint() == deck.fingerprint():
                    outcomes = {
                        "opp_a|0|p1": 1,
                        "opp_a|1|p1": 1,
                        "opp_b|0|p1": 0,
                        "opp_b|1|p1": 1,
                    }
                else:
                    outcomes = {
                        "opp_a|0|p1": 0,
                        "opp_a|1|p1": 0,
                        "opp_b|0|p1": 0,
                        "opp_b|1|p1": 1,
                    }
                results.append(
                    _make_eval_result(
                        d,
                        sum(outcomes.values()) / len(outcomes),
                        [("opp_a", 0, 2, False), ("opp_b", 0, 2, False)],
                        per_game_outcomes=outcomes,
                    )
                )
            return results

    mock_ab = MockAblationEvaluator()
    analyzer = AblationAnalyzer(mock_ab, validator)  # type: ignore[arg-type]
    ab_out = analyzer.analyze(deck, ["C-BENCH"], total_seeds=2, top_n=1)
    assert mock_ab.calls == 1
    assert len(ab_out) == 1
    assert math.isclose(ab_out[0].per_opponent_delta["opp_a"], 1.0)
    assert math.isclose(ab_out[0].per_opponent_delta["opp_b"], 0.0)
    assert ab_out[0].to_dict()["per_opponent_delta"] == {"opp_a": 1.0, "opp_b": 0.0}

    # Verify merge_card_attribution diagnoses core / tech / weak / flex properly.
    ab_entries = [
        AblationEntry(
            card_id="C-CORE",
            card_name="Core Card",
            copies=4,
            replacement_id="C-BENCH",
            delta_wr=0.025,
            se=0.008,
            z_score=3.1,
            n_pairs=100,
            per_opponent_delta={"opp_a": 0.03, "opp_b": 0.02, "opp_c": 0.025},
        ),
        AblationEntry(
            card_id="C-TECH",
            card_name="Tech Card",
            copies=2,
            replacement_id="C-BENCH",
            delta_wr=0.015,
            se=0.008,
            z_score=1.8,
            n_pairs=100,
            per_opponent_delta={"opp_a": 0.05, "opp_b": 0.01, "opp_c": 0.0},
        ),
        AblationEntry(
            card_id="C-WEAK",
            card_name="Weak Card",
            copies=1,
            replacement_id="C-BENCH",
            delta_wr=-0.025,
            se=0.02,
            z_score=-1.25,
            n_pairs=100,
            per_opponent_delta={"opp_a": -0.02, "opp_b": -0.03, "opp_c": -0.02},
        ),
        AblationEntry(
            card_id="C-FLEX",
            card_name="Flex Card",
            copies=2,
            replacement_id="C-BENCH",
            delta_wr=-0.006,
            se=0.01,
            z_score=-0.6,
            n_pairs=100,
            per_opponent_delta={"opp_a": -0.01, "opp_b": 0.0, "opp_c": -0.005},
        ),
    ]
    rows = merge_card_attribution(
        deck,
        cat,
        {"C-CORE": CardGameStats(total_games=10, opening_games=4, opening_wins=3)},
        ab_entries,
        opponent_names={"opp_a": "Red Luffy", "opp_b": "Purple Kaido", "opp_c": "Blue Nami"},
    )
    by_id = {r["card_id"]: r for r in rows}

    assert by_id["C-CORE"]["role"] == "core"
    assert by_id["C-CORE"]["role_label_zh"] == "核心主力"
    assert by_id["C-CORE"]["positive_matchups"] == 3
    assert by_id["C-CORE"]["total_matchups"] == 3
    assert by_id["C-CORE"]["top_matchup"] == "Red Luffy"

    assert by_id["C-TECH"]["role"] == "tech"
    assert by_id["C-TECH"]["role_label_zh"] == "特定對局 Tech"
    assert by_id["C-TECH"]["positive_matchups"] == 2
    assert by_id["C-TECH"]["top_matchup"] == "Red Luffy"
    assert math.isclose(by_id["C-TECH"]["top_matchup_delta"], 0.05)

    assert by_id["C-WEAK"]["role"] == "weak"
    assert by_id["C-WEAK"]["role_label_zh"] == "可優化／反效果"

    assert by_id["C-FLEX"]["role"] == "flex"
    assert by_id["C-FLEX"]["role_label_zh"] == "彈性卡位"

    assert by_id["C-NOAB-4"]["role"] == "core"
    assert by_id["C-NOAB-1"]["role"] == "flex"


def test_build_opponent_strength_audit(tmp_path: Path):
    adapters_dir = tmp_path / "adapters"
    adapters_dir.mkdir()
    (adapters_dir / "scorer-adapter-op18-021.json").write_text("{}", encoding="utf-8")
    (adapters_dir / "scorer-adapter-op18-030.json").write_text("{}", encoding="utf-8")
    (adapters_dir / "scorer-adapter-op18-040.json").write_text("{}", encoding="utf-8")

    opponents = [
        MetaOpponent(id="o_nospec", name="No Spec", leader="OP18-099", weight=0.25),
        MetaOpponent(id="o_weak", name="Weak Opp", leader="OP18-021", weight=0.25),
        MetaOpponent(id="o_hard", name="Hard Opp", leader="OP18-030", weight=0.25),
        MetaOpponent(id="o_ok", name="OK Opp", leader="OP18-040", weight=0.25),
    ]
    champ_matchups = [
        {"opponent_id": "o_nospec", "win_rate": 0.50, "games": 20},
        {"opponent_id": "o_weak", "win_rate": 0.85, "games": 20},
        {"opponent_id": "o_hard", "win_rate": 0.35, "games": 20},
        {"opponent_id": "o_ok", "win_rate": 0.55, "games": 8},  # < 10 games: stays ok
    ]
    human_matchups = [
        {"opponent_id": "o_nospec", "win_rate": 0.50, "games": 20},
        {"opponent_id": "o_weak", "win_rate": 0.82, "games": 15},
        {"opponent_id": "o_hard", "win_rate": 0.40, "games": 15},
        {"opponent_id": "o_ok", "win_rate": 0.90, "games": 5},  # < 10 games: no warning
    ]
    audit = build_opponent_strength_audit(champ_matchups, human_matchups, opponents, adapters_dir)
    assert audit["specialist_count"] == 3
    assert audit["total_opponents"] == 4
    assert audit["all_specialists"] is False
    by_id = {r["opponent_id"]: r for r in audit["rows"]}
    assert by_id["o_nospec"]["status"] == "no_specialist"
    assert by_id["o_nospec"]["has_specialist"] is False
    assert by_id["o_weak"]["status"] == "weak_opponent_warning"
    assert by_id["o_hard"]["status"] == "hard_matchup"
    assert by_id["o_ok"]["status"] == "ok"


def test_compare_run_summaries():
    cards = {
        "C-1": _make_card("C-1", name="Alpha"),
        "C-2": _make_card("C-2", name="Beta"),
        "C-3": _make_card("C-3", name="Gamma"),
        "C-4": _make_card("C-4", name="Delta"),
    }
    cat = CardCatalog(cards, frozenset(), (), {}, [])

    # Mix nested reports/summary.json format (A) and flat final_summary.json format (B).
    summary_a = {
        "champion_cards": {"C-1": 4, "C-2": 4, "C-3": 2},
        "validation": {
            "champion": {
                "weighted_wr": 0.55,
                "per_matchup": [
                    {"opponent_id": "opp1", "opponent_name": "Opp One", "win_rate": 0.60},
                    {"opponent_id": "opp2", "opponent_name": "Opp Two", "win_rate": 0.40},
                ],
            },
            "vs_human_paired": {"delta_wr": 0.02},
            "blind_generalization": {"weighted_wr": 0.51},
        },
    }
    summary_b = {
        "champion_cards": {"C-1": 4, "C-2": 2, "C-4": 4},
        "heldout_wr": 0.62,
        "vs_human_paired": {"delta_wr": 0.09},
        "blind_wr": 0.58,
        "per_matchup": [
            {"opponent_id": "opp1", "opponent_name": "Opp One", "win_rate": 0.55},
            {"opponent_id": "opp2", "opponent_name": "Opp Two", "win_rate": 0.65},
        ],
    }

    cmp = compare_run_summaries(summary_a, summary_b, cat)
    assert math.isclose(cmp["heldout_wr_a"], 0.55)
    assert math.isclose(cmp["heldout_wr_b"], 0.62)
    assert math.isclose(cmp["heldout_wr_delta"], 0.07)
    assert math.isclose(cmp["human_delta_a"], 0.02)
    assert math.isclose(cmp["human_delta_b"], 0.09)
    assert cmp["unique_cards_a"] == 3
    assert cmp["unique_cards_b"] == 3
    assert math.isclose(cmp["blind_wr_a"], 0.51)
    assert math.isclose(cmp["blind_wr_b"], 0.58)
    assert cmp["shared_cards"] == 6  # C-1:4 + C-2:2
    assert cmp["added"] == [{"card_id": "C-4", "name": "Delta", "copies_a": 0, "copies_b": 4, "delta": 4}]
    assert cmp["removed"] == [{"card_id": "C-3", "name": "Gamma", "copies_a": 2, "copies_b": 0, "delta": -2}]
    assert cmp["changed"] == [{"card_id": "C-2", "name": "Beta", "copies_a": 4, "copies_b": 2, "delta": -2}]
    assert len(cmp["matchup_deltas"]) == 2
    by_opp = {r["opponent_id"]: r for r in cmp["matchup_deltas"]}
    assert math.isclose(by_opp["opp1"]["delta_wr"], -0.05)
    assert math.isclose(by_opp["opp2"]["delta_wr"], 0.25)


def test_polish_block_swaps_under_min_copies_2():
    from optcg_opt.config import ConstraintsConfig

    _cat, _base_v = _make_synthetic_catalog(20)
    validator = DeckValidator(
        _cat,
        constraints=ConstraintsConfig(min_copies_per_card=2, max_unique_cards=14),
    )
    # 12x4 + 1x2 = 50 cards (13 unique); bench starts at OP18-014
    start_counts = {f"OP18-{i:03d}": 4 for i in range(1, 13)}
    start_counts["OP18-013"] = 2
    start_deck = Deck("L-001", start_counts)
    assert validator.validate(start_deck) == []
    ranked_pool = [f"OP18-{i:03d}" for i in range(14, 21)] + [
        f"OP18-{i:03d}" for i in range(1, 14)
    ]

    seen_bench_adds: list[Deck] = []

    class BenchWinEvaluator:
        def evaluate_many(
            self, decks: list[Deck], n_seeds: int, seed_prefix: str, **kwargs
        ) -> list[EvalResult]:
            out: list[EvalResult] = []
            for d in decks:
                assert validator.validate(d) == []
                if d.cards.get("OP18-014", 0) >= 2:
                    seen_bench_adds.append(d)
                    outcomes = {f"opp1|{g}|p1": 1 for g in range(8)}
                    out.append(
                        _make_eval_result(
                            d, 1.0, [("opp1", 8, 8, False)], per_game_outcomes=outcomes
                        )
                    )
                else:
                    outcomes = {f"opp1|{g}|p1": 0 for g in range(8)}
                    out.append(
                        _make_eval_result(
                            d, 0.0, [("opp1", 0, 8, False)], per_game_outcomes=outcomes
                        )
                    )
            return out

    final_deck, log = run_coordinate_polish(
        start_deck=start_deck,
        evaluator=BenchWinEvaluator(),  # type: ignore[arg-type]
        validator=validator,
        ranked_pool=ranked_pool,
        max_steps=1,
        polish_seeds=4,
        seed_prefix="polish-block",
        objective="weighted",
    )
    assert seen_bench_adds, "Expected block-swap neighbors introducing OP18-014"
    assert validator.validate(final_deck) == []
    assert final_deck.cards.get("OP18-014", 0) >= 2
    assert log[0]["accepted"] is True
    assert log[0]["n_pairs"] == 8

    # Also verify a 2-of unlocked card can be dropped completely when min_copies_per_card=2
    full_14 = {f"OP18-{i:03d}": 4 for i in range(1, 12)}
    full_14["OP18-012"] = 2
    full_14["OP18-013"] = 2
    full_14["OP18-015"] = 2
    deck_14 = Deck("L-001", full_14)
    assert validator.validate(deck_14) == []
    dropped_2of: list[Deck] = []

    class Drop2OfEvaluator:
        def evaluate_many(
            self, decks: list[Deck], n_seeds: int, seed_prefix: str, **kwargs
        ) -> list[EvalResult]:
            for d in decks[1:]:
                assert validator.validate(d) == []
                if "OP18-013" not in d.cards and d.cards.get("OP18-014", 0) == 2:
                    dropped_2of.append(d)
            return [
                _make_eval_result(
                    d,
                    0.5,
                    [("opp1", 2, 4, False)],
                    per_game_outcomes={f"opp1|{g}|p1": g % 2 for g in range(4)},
                )
                for d in decks
            ]

    run_coordinate_polish(
        start_deck=deck_14,
        evaluator=Drop2OfEvaluator(),  # type: ignore[arg-type]
        validator=validator,
        ranked_pool=ranked_pool,
        max_steps=1,
        polish_seeds=2,
        seed_prefix="polish-drop2",
        max_neighbors_per_step=120,
        objective="weighted",
    )
    assert dropped_2of, "Expected block swap dropping 2-of OP18-013 for bench OP18-014"


def test_polish_rejects_one_pair_fluke():
    _cat, validator = _make_synthetic_catalog(20)
    start_counts = {f"OP18-{i:03d}": 4 for i in range(1, 13)}
    start_counts["OP18-013"] = 2
    start_deck = Deck("L-001", start_counts)
    ranked_pool = [f"OP18-{i:03d}" for i in range(14, 21)]

    class OnePairFlukeEvaluator:
        def evaluate_many(
            self, decks: list[Deck], n_seeds: int, seed_prefix: str, **kwargs
        ) -> list[EvalResult]:
            out: list[EvalResult] = []
            for idx, d in enumerate(decks):
                val = 0 if idx == 0 else 1
                out.append(
                    _make_eval_result(
                        d,
                        float(val),
                        [("opp1", val, 1, False)],
                        per_game_outcomes={"opp1|0|p1": val},
                    )
                )
            return out

    for obj in ("weighted", "robust_core"):
        final_deck, log = run_coordinate_polish(
            start_deck=start_deck,
            evaluator=OnePairFlukeEvaluator(),  # type: ignore[arg-type]
            validator=validator,
            ranked_pool=ranked_pool,
            max_steps=1,
            polish_seeds=1,
            seed_prefix=f"fluke-{obj}",
            objective=obj,
        )
        assert final_deck.fingerprint() == start_deck.fingerprint()
        assert log[0]["n_pairs"] == 1
        assert math.isinf(log[0]["z_score"])
        assert log[0]["accepted"] is False


def test_ablation_constrained_and_skips_banned_replacement():
    from optcg_opt.config import ConstraintsConfig

    cat, _base_v = _make_synthetic_catalog(20)
    validator = DeckValidator(
        cat,
        constraints=ConstraintsConfig(
            min_copies_per_card=2,
            max_unique_cards=14,
            banned_cards=["OP18-019"],
        ),
    )
    counts = {f"OP18-{i:03d}": 4 for i in range(1, 13)}
    counts["OP18-013"] = 2
    deck = Deck("L-001", counts)
    assert validator.validate(deck) == []

    class DummyAbEval:
        def evaluate_many(
            self, decks: list[Deck], total_seeds: int, seed_prefix: str, **kwargs
        ) -> list[EvalResult]:
            return [
                _make_eval_result(
                    d,
                    0.5,
                    [("opp1", 2, 4, False)],
                    per_game_outcomes={f"opp1|{g}|p1": g % 2 for g in range(4)},
                )
                for d in decks
            ]

    analyzer = AblationAnalyzer(DummyAbEval(), validator)  # type: ignore[arg-type]
    # OP18-019 is user-banned and first in ranked_pool; must skip to OP18-020.
    entries = analyzer.analyze(deck, ["OP18-019", "OP18-020"], total_seeds=2, top_n=13)
    assert len(entries) == 13
    assert all(e.replacement_id == "OP18-020" for e in entries)


def test_compare_run_summaries_train_vs_blind_and_leaders():
    cat = CardCatalog({"C-1": _make_card("C-1")}, frozenset(), (), {}, [])
    summary_a = {
        "leader": "OP18-060",
        "champion_cards": {"C-1": 4},
        "train_vs_blind": {"blind_wr": 0.61},
        "blind_wr": 0.11,  # legacy key should be overridden by train_vs_blind.blind_wr
    }
    summary_b = {
        "leader": "OP09-042",
        "champion_cards": {"C-1": 4},
        "validation": {
            "train_vs_blind": {"blind_wr": 0.57},
            "blind_generalization": {"weighted_wr": 0.22},
        },
    }
    cmp = compare_run_summaries(summary_a, summary_b, cat)
    assert cmp["leader_a"] == "OP18-060"
    assert cmp["leader_b"] == "OP09-042"
    assert math.isclose(cmp["blind_wr_a"], 0.61)
    assert math.isclose(cmp["blind_wr_b"], 0.57)


def test_atomic_write_json_sanitizes_non_finite_floats(tmp_path: Path):
    import json

    import pytest

    from optcg_opt.search import atomic_write_json

    out = tmp_path / "metrics.json"
    atomic_write_json(
        out,
        {
            "pos_inf": float("inf"),
            "neg_inf": float("-inf"),
            "nan_val": float("nan"),
            "nested": [1, True, 2.5, {"z": float("inf"), "ok": "yes"}],
        },
    )

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-RFC8259 constant: {token}")

    parsed = json.loads(out.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    assert parsed["pos_inf"] is None
    assert parsed["neg_inf"] is None
    assert parsed["nan_val"] is None
    assert parsed["nested"] == [1, True, 2.5, {"z": None, "ok": "yes"}]
    with pytest.raises(ValueError):
        json.loads('{"x": Infinity}', parse_constant=_reject_constant)

