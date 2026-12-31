"""Tests for Extra format, set constraints, MultiLeaderConfig, meta_extra.yaml, and advanced search."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from optcg_opt.advanced_search import (
    bandit_screen_full_pool,
    compute_objective_score,
    map_elites_select,
    synergy_package_mutate,
)
from optcg_opt.config import (
    DEFAULT_META_PATH,
    ConstraintsConfig,
    MultiLeaderConfig,
    PresetConfig,
    RunConfig,
    load_meta_opponents,
)
from optcg_opt.evaluator import EvalResult, MatchupStats
from optcg_opt.legality import CardCatalog, CardInfo, Deck, DeckValidator, parse_card_set

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / ".cache" / "artifacts"
CATALOG_PATH = ARTIFACTS / "legality-catalog.json"
ASSETS_PATH = ARTIFACTS / "compact-assets.json"
META_EXTRA_PATH = REPO_ROOT / "configs" / "meta_extra.yaml"


def _catalog() -> CardCatalog:
    return CardCatalog.from_json(CATALOG_PATH)


def _make_card(
    card_number: str,
    *,
    category: str = "character",
    colors: tuple[str, ...] = ("Red",),
    types: tuple[str, ...] = ("Straw Hat Crew",),
    cost: int | None = 2,
    counter: int | None = 1000,
    copy_limit: int = 4,
    standard_legal: bool = True,
    banned: bool = False,
    event_restricted: bool = False,
) -> CardInfo:
    return CardInfo(
        card_number=card_number,
        name=card_number,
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
        standard_legal=standard_legal,
        standard_reason="" if standard_legal else "block 1 rotated out of Standard",
        banned=banned,
        event_restricted=event_restricted,
        deck_type_restriction="",
        deck_event_cost_limit=None,
        deck_cost_limit=None,
    )


def _make_eval_result(
    deck: Deck,
    weighted_wr: float,
    matchup_wrs: list[tuple[str, int, int]],
    per_game_outcomes: dict[str, int] | None = None,
) -> EvalResult:
    per_matchup = [
        MatchupStats(
            opponent_id=oid,
            opponent_name=oid,
            weight=1.0 / max(1, len(matchup_wrs)),
            is_mirror=False,
            games=games,
            wins=wins,
        )
        for oid, wins, games in matchup_wrs
    ]
    return EvalResult(
        deck=deck,
        weighted_wr=weighted_wr,
        weighted_se=0.01,
        ci95_low=max(0.0, weighted_wr - 0.02),
        ci95_high=min(1.0, weighted_wr + 0.02),
        total_games=sum(g for _, _, g in matchup_wrs),
        total_truncated=0,
        per_matchup=per_matchup,
        per_game_outcomes=dict(per_game_outcomes) if per_game_outcomes is not None else {},
    )


def test_parse_card_set_and_constraints_normalization():
    assert parse_card_set("OP18-060") == ("OP", 18, "OP18")
    assert parse_card_set("op01-025 ") == ("OP", 1, "OP01")
    assert parse_card_set("EB05-010") == ("EB", 5, "EB05")
    assert parse_card_set("ST38-001") == ("ST", 38, "ST38")
    assert parse_card_set("PRB02-001") == ("PRB", 2, "PRB02")
    assert parse_card_set("P-116") == ("P", None, "P")

    cfg = ConstraintsConfig(
        allowed_sets=["op18", " EB05 ", "OP18", "", "p"],
        max_set_number=17,
    ).normalized()
    assert cfg.allowed_sets == ["EB05", "OP18", "P"]
    assert cfg.max_set_number == 17


def test_extra_format_vs_standard_rules():
    cat = _catalog()
    v_std = DeckValidator(cat, format_name="standard")
    v_ext = DeckValidator(cat, format_name="extra")
    v_ext_upper = DeckValidator(cat, format_name="EXTRA")

    # Block-1 rotated card OP01-025 and rotated Leader P-011
    assert not cat.cards["OP01-025"].standard_legal
    assert not cat.cards["P-011"].standard_legal
    assert v_std._is_card_legal_for_leader(cat.cards["OP01-025"], cat.cards["OP13-004"]) is not None
    assert v_ext._is_card_legal_for_leader(cat.cards["OP01-025"], cat.cards["OP13-004"]) is None
    assert v_ext_upper._is_card_legal_for_leader(cat.cards["OP01-025"], cat.cards["OP13-004"]) is None

    # Build a 50-card Red deck using rotated Leader P-011 and rotated card OP01-025
    red_pool_ext = [c.card_number for c in v_ext.legal_pool("P-011") if c.card_number != "OP01-025"]
    cards: dict[str, int] = {"OP01-025": 4}
    for cid in red_pool_ext:
        if sum(cards.values()) >= 50:
            break
        add = min(4, 50 - sum(cards.values()), cat.cards[cid].copy_limit)
        cards[cid] = add
    rotated_deck = Deck(leader="P-011", cards=cards)

    assert v_ext.validate(rotated_deck) == []
    std_errs = v_std.validate(rotated_deck)
    assert any("P-011" in e and "Standard" in e for e in std_errs)
    assert any("OP01-025" in e and "Standard" in e for e in std_errs)

    # Official banlist, BANNED_PAIRS, color mismatch, event_restricted, copyLimit, and Leader restrictions still apply in Extra
    base = cat.default_community_deck("OP18-060")
    assert base is not None
    assert v_ext.validate(base) == []

    banned = base.copy()
    banned.cards["OP06-047"] = 1
    banned.cards["OP18-093"] -= 1
    assert any("OP06-047" in e and "banned" in e for e in v_ext.validate(banned))

    pair = base.copy()
    pair.cards["OP07-115"] = 1
    pair.cards["EB04-058"] = 1
    pair.cards["OP18-093"] -= 2
    assert any("OP07-115" in e and "EB04-058" in e for e in v_ext.validate(pair))

    red_char = next(
        c for c in cat.cards.values() if c.category == "character" and c.colors == ("Red",) and not c.banned
    )
    wrong_color = base.copy()
    wrong_color.cards[red_char.card_number] = 1
    wrong_color.cards["OP18-093"] -= 1
    assert any(red_char.card_number in e and "does not match" in e for e in v_ext.validate(wrong_color))

    too_many = base.copy()
    too_many.cards["OP18-064"] = 5
    too_many.cards["OP18-093"] -= 1
    assert any("OP18-064" in e and "at most 4" in e for e in v_ext.validate(too_many))

    # event_restricted leader SEALED-LUFFY rejected in Extra
    sealed = Deck(leader="SEALED-LUFFY", cards=dict(base.cards))
    assert any("SEALED-LUFFY" in e and "event-restricted" in e for e in v_ext.validate(sealed))

    # Synthetic FIX-* fixture cards excluded from Extra legal_pool and rejected by validate
    assert not any(c.card_number.startswith("FIX-") for c in v_ext.legal_pool("OP18-060"))
    assert not any(c.card_number.startswith("FIX-") for c in v_ext.legal_pool("P-011"))
    fix_deck = base.copy()
    fix_deck.cards["FIX-001"] = 1
    fix_deck.cards["OP18-093"] -= 1
    assert any("FIX-001" in e and "fixture" in e for e in v_ext.validate(fix_deck))
    assert any("FIX-LEADER-R" in e and "fixture" in e for e in v_ext.validate(Deck(leader="FIX-LEADER-R", cards=dict(base.cards))))

    # Leader restriction still enforced in Extra
    restricted_ldr = next(
        c
        for c in cat.cards.values()
        if c.category == "leader"
        and (c.deck_type_restriction or c.deck_event_cost_limit is not None or c.deck_cost_limit is not None)
    )
    ext_pool_ids = {c.card_number for c in v_ext.legal_pool(restricted_ldr.card_number)}
    for card in cat.cards.values():
        if (
            restricted_ldr.deck_event_cost_limit is not None
            and card.category == "event"
            and (card.cost or 0) >= restricted_ldr.deck_event_cost_limit
        ):
            assert card.card_number not in ext_pool_ids
        if restricted_ldr.deck_cost_limit is not None and (card.cost or 0) >= restricted_ldr.deck_cost_limit:
            assert card.card_number not in ext_pool_ids
        if restricted_ldr.deck_type_restriction and restricted_ldr.deck_type_restriction not in card.types:
            assert card.card_number not in ext_pool_ids


def test_allowed_sets_and_max_set_number_constraints():
    cat = _catalog()
    base = cat.default_community_deck("OP18-060")
    assert base is not None

    # allowed_sets filters pool and validate(), skipped when check_user_constraints=False
    v_allowed = DeckValidator(cat, constraints=ConstraintsConfig(allowed_sets=["op18", "eb05"]))
    pool_allowed = v_allowed.legal_pool("OP18-060")
    assert pool_allowed
    for card in pool_allowed:
        _, _, set_code = parse_card_set(card.card_number)
        assert set_code in {"OP18", "EB05"}
    errs_allowed = v_allowed.validate(base, check_user_constraints=True)
    if any(parse_card_set(cn)[2] not in {"OP18", "EB05"} for cn in base.cards):
        assert any("allowed_sets" in e for e in errs_allowed)
    assert v_allowed.validate(base, check_user_constraints=False) == []

    # max_set_number=17 excludes OP18-* while keeping non-OP sets (EB05, ST38, P, PRB02)
    v_pre18 = DeckValidator(cat, constraints=ConstraintsConfig(max_set_number=17))
    pool_pre18 = v_pre18.legal_pool("OP18-060")
    pool_pre18_ids = {c.card_number for c in pool_pre18}
    assert pool_pre18
    assert not any(cid.startswith("OP18-") for cid in pool_pre18_ids)
    assert any(parse_card_set(cid)[0] == "OP" and parse_card_set(cid)[1] == 17 for cid in pool_pre18_ids)
    assert any(parse_card_set(cid)[0] != "OP" for cid in pool_pre18_ids)
    # Non-OP sets explicitly verified
    non_op_card = next(
        c for c in cat.cards.values() if parse_card_set(c.card_number)[0] in {"EB", "ST", "P"} and c.standard_legal and not c.banned and c.category != "leader" and not c.event_restricted and any(col in ("Purple", "Black") for col in c.colors)
    )
    assert non_op_card.card_number in pool_pre18_ids
    errs_pre18 = v_pre18.validate(base, check_user_constraints=True)
    assert any("OP18-" in e and "max_set_number=17" in e for e in errs_pre18)
    assert v_pre18.validate(base, check_user_constraints=False) == []


def test_meta_extra_yaml_valid():
    cat = _catalog()
    assets = json.loads(ASSETS_PATH.read_text(encoding="utf-8"))
    v_ext = DeckValidator(cat, format_name="extra")
    opps = load_meta_opponents(META_EXTRA_PATH)
    assert len(opps) == 10
    assert math.isclose(sum(o.weight for o in opps), 1.0, rel_tol=1e-9)

    leaders = {o.leader for o in opps}
    assert any(lid.startswith("OP18-") for lid in leaders)
    assert any(lid.startswith(("OP05-", "OP09-", "ST10-")) for lid in leaders)

    for opp in opps:
        assert opp.id in assets["decks"], f"{opp.id} missing from compact-assets.json"
        asset = assets["decks"][opp.id]
        deck = Deck(leader=asset["leader"], cards=asset["counts"])
        errs = v_ext.validate(deck, check_user_constraints=False)
        assert errs == [], f"{opp.id} invalid in Extra: {errs}"
        adapter_path = ARTIFACTS / "models" / "model-v74-ppo" / f"scorer-adapter-{opp.leader.lower()}.json"
        assert adapter_path.is_file(), f"Missing adapter for {opp.leader}"


def test_run_config_and_multi_leader_config_save(tmp_path: Path):
    opps = load_meta_opponents(DEFAULT_META_PATH)
    run_cfg = RunConfig(
        leader="OP18-060",
        preset=PresetConfig(),
        work_dir=tmp_path / "work",
        artifacts_dir=ARTIFACTS,
        meta_opponents=opps,
    )
    assert run_cfg.format_name == "standard"
    assert run_cfg.objective == "weighted"
    assert math.isclose(run_cfg.minimax_alpha, 0.25)
    assert run_cfg.search_mode == "hybrid_bandit"

    multi_cfg = MultiLeaderConfig(
        leaders=["OP18-060", "OP18-021"],
        preset=PresetConfig(name="quick"),
        work_dir=tmp_path / "multi_work",
        artifacts_dir=ARTIFACTS,
        meta_opponents=opps,
        format_name="extra",
        objective="minimax_blend",
        minimax_alpha=0.35,
        constraints=ConstraintsConfig(allowed_sets=["OP18"], max_set_number=18),
    )
    out_file = tmp_path / "nested" / "multi_config.json"
    multi_cfg.save(out_file)
    assert out_file.is_file()
    assert not out_file.with_suffix(".json.tmp").exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["leaders"] == ["OP18-060", "OP18-021"]
    assert loaded["format_name"] == "extra"
    assert loaded["objective"] == "minimax_blend"
    assert math.isclose(loaded["minimax_alpha"], 0.35)
    assert loaded["dynamic_meta_rounds"] == 1
    assert loaded["search_mode"] == "hybrid_bandit"
    assert loaded["work_dir"] == str(tmp_path / "multi_work")
    assert loaded["artifacts_dir"] == str(ARTIFACTS)


def test_compute_objective_score():
    deck = Deck(leader="OP18-060", cards={})
    res = _make_eval_result(
        deck,
        weighted_wr=0.60,
        matchup_wrs=[("m1", 8, 10), ("m2", 2, 10), ("m3_empty", 0, 0)],
    )
    assert math.isclose(compute_objective_score(res, "weighted"), 0.60)
    # min over games > 0 is 0.20 (ignores m3_empty with 0 games)
    assert math.isclose(compute_objective_score(res, "minimax_blend", 0.25), 0.75 * 0.60 + 0.25 * 0.20)
    # Clamp alpha to [0, 1]
    assert math.isclose(compute_objective_score(res, "minimax_blend", -0.5), 0.60)
    assert math.isclose(compute_objective_score(res, "minimax_blend", 1.5), 0.20)

    empty_res = _make_eval_result(deck, weighted_wr=0.55, matchup_wrs=[("m1", 0, 0)])
    assert math.isclose(compute_objective_score(empty_res, "minimax_blend", 0.4), 0.55)

    with pytest.raises(ValueError, match="Unknown objective"):
        compute_objective_score(res, "unknown_obj")


def test_bandit_screen_full_pool_mock_evaluator():
    # Build synthetic small catalog with 1 leader + 20 cards (enough for 50-card anchor + probes)
    leader = _make_card("L-001", category="leader", cost=None, counter=None)
    cards = {"L-001": leader}
    for i in range(1, 21):
        cid = f"OP18-{i:03d}"
        cards[cid] = _make_card(cid, cost=(i % 5) + 1)
    cat = CardCatalog(cards, frozenset(), (), {}, [])
    validator = DeckValidator(cat)

    # Known ground-truth anchor deck: 4x OP18-001..OP18-012 + 2x OP18-013 = 50
    anchor_counts = {f"OP18-{i:03d}": 4 for i in range(1, 13)}
    anchor_counts["OP18-013"] = 2
    cat.community_decks_by_leader["L-001"] = [{"cards": anchor_counts, "isDefault": True}]

    good_add = "OP18-019"   # not in anchor: helps strongly when added
    bad_add = "OP18-020"    # not in anchor: hurts strongly when added
    must_keep = "OP18-001"  # maxed in anchor: removing it hurts, so score should be strongly positive

    class MockEvaluator:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int, int]] = []
            self.prefixes: set[str] = set()

        def _score_deck(self, deck: Deck, seed_prefix: str, total_seeds: int) -> EvalResult:
            assert validator.validate(deck) == []
            outcomes: dict[str, int] = {}
            wins = 0
            n_games = total_seeds * 2
            # Deterministic card-based win pattern using paired keys
            for g in range(n_games):
                base = 1 if (g % 2 == 0) else 0
                if deck.cards.get(good_add, 0) > 0:
                    val = 1
                elif deck.cards.get(bad_add, 0) > 0 or deck.cards.get(must_keep, 0) == 0:
                    val = 0
                else:
                    val = base
                outcomes[f"opp|{g}|p1"] = val
                wins += val
            return _make_eval_result(
                deck,
                wins / max(1, n_games),
                [("opp", wins, n_games)],
                per_game_outcomes=outcomes,
            )

        def evaluate(self, deck: Deck, total_seeds: int, seed_prefix: str, **kwargs) -> EvalResult:
            self.prefixes.add(seed_prefix)
            self.calls.append(("single", total_seeds, 1))
            return self._score_deck(deck, seed_prefix, total_seeds)

        def evaluate_many(self, decks: list[Deck], total_seeds: int, seed_prefix: str, **kwargs) -> list[EvalResult]:
            self.prefixes.add(seed_prefix)
            self.calls.append(("many", total_seeds, len(decks)))
            return [self._score_deck(d, seed_prefix, total_seeds) for d in decks]

    mock_eval = MockEvaluator()
    scores, ranked, anchor = bandit_screen_full_pool(
        "L-001",
        mock_eval,  # type: ignore[arg-type]
        validator,
        screen_seeds=9,
        seed_prefix="test-bandit",
        rng_seed=42,
        rounds=3,
        chunk_size=5,
    )
    assert validator.validate(anchor) == []
    assert set(scores.keys()) == {f"OP18-{i:03d}" for i in range(1, 21)}
    assert len(ranked) == 20
    assert scores[good_add] > 0.3
    assert scores[must_keep] > 0.3
    assert scores[bad_add] < -0.3
    assert ranked.index(good_add) < ranked.index(bad_add)
    assert ranked.index(must_keep) < ranked.index(bad_add)
    # Verify 3 distinct round prefixes were used and later rounds pruned cards
    assert mock_eval.prefixes == {"test-bandit:r0", "test-bandit:r1", "test-bandit:r2"}
    total_probe_evals = sum(n for kind, _, n in mock_eval.calls if kind == "many")
    assert total_probe_evals < 20 * 3  # successive elimination saved evaluations

    # Edge case: screen_seeds=0
    zero_scores, zero_ranked, _ = bandit_screen_full_pool(
        "L-001",
        mock_eval,  # type: ignore[arg-type]
        validator,
        screen_seeds=0,
        seed_prefix="zero",
    )
    assert all(v == 0.0 for v in zero_scores.values())
    assert len(zero_ranked) == 20


def test_map_elites_select_global_plus_distinct_niches():
    leader = _make_card("L-001", category="leader", cost=None, counter=None)
    # Two distinct niches via (non_counter_bucket, avg_cost_bucket)
    c_low_ctr = _make_card("C-001", cost=2, counter=1000, copy_limit=50)
    c_high_nc = _make_card("C-002", cost=6, counter=0, copy_limit=50)
    c_mid_nc = _make_card("C-003", cost=4, counter=0, copy_limit=50)
    c_alt = _make_card("C-004", cost=2, counter=1000, copy_limit=50)
    cat = CardCatalog(
        {"L-001": leader, "C-001": c_low_ctr, "C-002": c_high_nc, "C-003": c_mid_nc, "C-004": c_alt},
        frozenset(),
        (),
        {},
        [],
    )

    d_niche_a1 = Deck("L-001", {"C-001": 50})
    d_niche_a2 = Deck("L-001", {"C-001": 49, "C-004": 1})
    d_niche_a3 = Deck("L-001", {"C-001": 48, "C-004": 2})  # same niche A, higher score than B/C
    d_niche_a4 = Deck("L-001", {"C-001": 47, "C-004": 3})  # same niche A
    d_niche_b = Deck("L-001", {"C-002": 50})                # distinct niche B (high non-counter, high cost)
    d_niche_c = Deck("L-001", {"C-003": 50})                # distinct niche C (high non-counter, mid cost)

    ranked = [
        (d_niche_a1, _make_eval_result(d_niche_a1, 0.70, [("m", 7, 10)])),
        (d_niche_a1.copy(), _make_eval_result(d_niche_a1, 0.70, [("m", 7, 10)])),  # duplicate fp
        (d_niche_a2, _make_eval_result(d_niche_a2, 0.69, [("m", 7, 10)])),
        (d_niche_a3, _make_eval_result(d_niche_a3, 0.68, [("m", 7, 10)])),
        (d_niche_a4, _make_eval_result(d_niche_a4, 0.67, [("m", 7, 10)])),
        (d_niche_b, _make_eval_result(d_niche_b, 0.62, [("m", 6, 10)])),
        (d_niche_c, _make_eval_result(d_niche_c, 0.60, [("m", 6, 10)])),
    ]
    elites = map_elites_select(ranked, cat, elites=4)
    fps = [d.fingerprint() for d in elites]
    assert len(elites) == 4
    assert len(set(fps)) == 4
    # Top global_quota = max(1, 4 // 2) = 2 are a1 and a2
    assert d_niche_a1.fingerprint() in fps[:2]
    assert d_niche_a2.fingerprint() in fps[:2]
    # Remaining 2 slots go to distinct niches B and C instead of lower-ranked niche A decks a3/a4
    assert d_niche_b.fingerprint() in fps
    assert d_niche_c.fingerprint() in fps

    # Edge cases
    assert map_elites_select(ranked, cat, elites=0) == []
    assert map_elites_select([], cat, elites=4) == []

    # Honors minimax_blend objective ordering
    mm_ranked = [
        (d_niche_a1, _make_eval_result(d_niche_a1, 0.65, [("m1", 10, 10), ("m2", 0, 10)])),  # mm(0.5)=0.325
        (d_niche_b, _make_eval_result(d_niche_b, 0.60, [("m1", 6, 10), ("m2", 6, 10)])),    # mm(0.5)=0.60
    ]
    mm_elites = map_elites_select(mm_ranked, cat, elites=1, objective="minimax_blend", minimax_alpha=0.5)
    assert [d.fingerprint() for d in mm_elites] == [d_niche_b.fingerprint()]


def test_synergy_package_mutate_legality_and_fallback():
    cat = _catalog()
    constraints = ConstraintsConfig(
        locked_cards={"OP18-093": 5},
        banned_cards=["OP05-077"],
        min_2k_counters=10,
        max_non_counters=24,
        max_set_number=18,
    )
    validator = DeckValidator(cat, constraints=constraints)
    pool = validator.legal_pool("OP18-060")
    weights = {c.card_number: 1.0 for c in pool}
    rng = random.Random(99)
    base = validator.sample_random_deck("OP18-060", rng, pool=pool, card_weights=weights)
    base_snapshot = dict(base.cards)

    # Confirm mutations stay strictly legal and never mutate input deck
    changed = 0
    for _ in range(30):
        mut = synergy_package_mutate(base, validator, rng, pool, weights)
        assert validator.validate(mut) == []
        assert base.cards == base_snapshot
        if mut.cards != base.cards:
            changed += 1
    assert changed > 0

    # Confirm 2-4 copy trait package swaps occur when leader/deck share trait with pool card
    t_leader = _make_card("L-T", category="leader", types=("PirateCrew",), cost=None, counter=None)
    t_cards: dict[str, CardInfo] = {"L-T": t_leader}
    for i in range(1, 13):
        cid = f"OP17-{i:03d}"
        t_cards[cid] = _make_card(cid, types=("Filler",))
    t_cards["OP17-013"] = _make_card("OP17-013", types=("Singleton",), copy_limit=2)
    t_cards["OP17-099"] = _make_card("OP17-099", types=("PirateCrew",))
    t_cat = CardCatalog(t_cards, frozenset(), (), {}, [])
    t_validator = DeckValidator(t_cat)
    t_pool = t_validator.legal_pool("L-T")
    t_weights = {c.card_number: 1.0 for c in t_pool}
    t_start = {f"OP17-{i:03d}": 4 for i in range(1, 13)}
    t_start["OP17-013"] = 2
    t_deck = Deck("L-T", t_start)
    assert t_validator.validate(t_deck) == []
    t_mut = synergy_package_mutate(t_deck, t_validator, random.Random(1), t_pool, t_weights)
    assert t_validator.validate(t_mut) == []
    assert 2 <= t_mut.cards.get("OP17-099", 0) <= 4

    # Verify fallback when trait pool has zero shared traits and banned pairs exist
    leader = _make_card("L-X", category="leader", types=("LeaderTrait",), cost=None, counter=None)
    cards: dict[str, CardInfo] = {"L-X": leader}
    for i in range(1, 17):
        cid = f"OP17-{i:03d}"
        cards[cid] = _make_card(cid, types=(f"UniqueTrait{i}",))
    pair_cat = CardCatalog(cards, frozenset(), (("OP17-001", "OP17-016"),), {}, [])
    pair_validator = DeckValidator(pair_cat, constraints=ConstraintsConfig(locked_cards={"OP17-001": 4}))
    pair_pool = pair_validator.legal_pool("L-X")
    pair_weights = {c.card_number: 1.0 for c in pair_pool}
    start_counts = {f"OP17-{i:03d}": 4 for i in range(1, 13)}
    start_counts["OP17-013"] = 2
    start_deck = Deck("L-X", start_counts)
    assert pair_validator.validate(start_deck) == []
    for _ in range(20):
        out = synergy_package_mutate(start_deck, pair_validator, rng, pair_pool, pair_weights)
        assert pair_validator.validate(out) == []
        assert "OP17-016" not in out.cards
