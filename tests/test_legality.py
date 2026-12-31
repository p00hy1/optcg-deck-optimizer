"""Tests for CardCatalog, Deck, DeckValidator, and configs/meta_standard.yaml."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from optcg_opt.config import (
    DEFAULT_META_PATH,
    DEFAULT_PRESETS_PATH,
    ConstraintsConfig,
    build_effective_meta,
    load_meta_opponents,
    load_preset,
)
from optcg_opt.legality import CardCatalog, Deck, DeckValidator

ARTIFACTS = Path(__file__).resolve().parents[1] / ".cache" / "artifacts"
CATALOG_PATH = ARTIFACTS / "legality-catalog.json"
ASSETS_PATH = ARTIFACTS / "compact-assets.json"


def _catalog() -> CardCatalog:
    return CardCatalog.from_json(CATALOG_PATH)


def test_op18_060_community_deck_with_five_sleeptids_is_valid():
    cat = _catalog()
    validator = DeckValidator(cat)
    decks = cat.community_decks("OP18-060")
    assert len(decks) >= 1
    found_five_sleeptids = False
    for d in decks:
        errs = validator.validate(d)
        assert errs == [], f"OP18-060 community list invalid: {errs}"
        if d.cards.get("OP18-093", 0) >= 5:
            found_five_sleeptids = True
    assert found_five_sleeptids, "Expected at least one OP18-060 community list with >=5 OP18-093"
    assert cat.cards["OP18-093"].copy_limit == 50


def test_rejects_excess_copies_wrong_color_banned_pair_and_size():
    cat = _catalog()
    validator = DeckValidator(cat)
    base = cat.default_community_deck("OP18-060")
    assert base is not None

    # 5 copies of normal 4-limit card (OP18-064) fails
    too_many = base.copy()
    too_many.cards["OP18-064"] = 5
    too_many.cards["OP18-093"] -= 1
    assert any("OP18-064" in e and "at most 4" in e for e in validator.validate(too_many))

    # Wrong color card (red-only OP13-004 is a leader; pick a red character)
    red_char = next(
        c for c in cat.cards.values() if c.category == "character" and c.colors == ("Red",) and c.standard_legal and not c.banned
    )
    wrong_color = base.copy()
    wrong_color.cards[red_char.card_number] = 1
    wrong_color.cards["OP18-093"] -= 1
    assert any(red_char.card_number in e and "does not match" in e for e in validator.validate(wrong_color))

    # Banned card (OP06-047)
    banned_d = base.copy()
    banned_d.cards["OP06-047"] = 1
    banned_d.cards["OP18-093"] -= 1
    assert any("OP06-047" in e and "banned" in e for e in validator.validate(banned_d))

    # Banned pair (OP07-115 + EB04-058)
    pair_d = base.copy()
    pair_d.cards["OP07-115"] = 1
    pair_d.cards["EB04-058"] = 1
    pair_d.cards["OP18-093"] -= 2
    assert any("OP07-115" in e and "EB04-058" in e for e in validator.validate(pair_d))

    # Wrong total card count (49 and 51)
    short_d = base.copy()
    short_d.cards["OP18-093"] -= 1
    assert any("exactly 50 cards" in e for e in validator.validate(short_d))

    long_d = base.copy()
    long_d.cards["OP18-093"] += 1
    assert any("exactly 50 cards" in e for e in validator.validate(long_d))


def test_leader_cost_restriction_enforced():
    cat = _catalog()
    validator = DeckValidator(cat)
    restricted_leaders = [
        c for c in cat.cards.values() if c.category == "leader" and (c.deck_type_restriction or c.deck_event_cost_limit is not None or c.deck_cost_limit is not None)
    ]
    assert restricted_leaders, "Expected at least one leader with deckbuilding restrictions"
    ldr = restricted_leaders[0]
    pool_ids = {c.card_number for c in validator.legal_pool(ldr.card_number)}
    for card in cat.cards.values():
        if ldr.deck_event_cost_limit is not None and card.category == "event" and (card.cost or 0) >= ldr.deck_event_cost_limit:
            assert card.card_number not in pool_ids
        if ldr.deck_cost_limit is not None and (card.cost or 0) >= ldr.deck_cost_limit:
            assert card.card_number not in pool_ids
        if ldr.deck_type_restriction and ldr.deck_type_restriction not in card.types:
            assert card.card_number not in pool_ids


def test_user_constraints_and_random_sampling():
    cat = _catalog()
    constraints = ConstraintsConfig(
        locked_cards={"OP18-093": 5},
        banned_cards=["OP05-077"],
        min_2k_counters=12,
        max_non_counters=20,
    )
    validator = DeckValidator(cat, constraints=constraints)
    rng = random.Random(123)
    for _ in range(5):
        deck = validator.sample_random_deck("OP18-060", rng)
        assert validator.validate(deck) == []
        assert deck.cards.get("OP18-093", 0) >= 5
        assert "OP05-077" not in deck.cards
        prof = cat.deck_profile(deck)
        assert prof["counter_2k"] >= 12
        assert prof["non_counter"] <= 20


def test_sim_text_roundtrip():
    cat = _catalog()
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None
    text = deck.to_sim_text()
    parsed = Deck.from_sim_text(text)
    assert parsed.leader == deck.leader
    assert parsed.cards == deck.cards


def test_meta_standard_yaml_and_presets_valid():
    cat = _catalog()
    assets = json.loads(ASSETS_PATH.read_text(encoding="utf-8"))
    validator = DeckValidator(cat)
    opps = load_meta_opponents(DEFAULT_META_PATH)
    assert len(opps) == 12
    assert math.isclose(sum(o.weight for o in opps), 1.0, rel_tol=1e-9)
    opp_leaders = {o.leader for o in opps}
    for required in ("OP09-042", "OP17-039", "OP18-021", "ST38-001", "ST10-002", "OP18-060", "EB05-010"):
        assert required in opp_leaders, f"Expected top-tier leader {required} in meta_standard.yaml"

    for opp in opps:
        assert opp.id in assets["decks"], f"Meta opponent {opp.id} missing from compact-assets.json"
        asset = assets["decks"][opp.id]
        deck = Deck(leader=asset["leader"], cards=asset["counts"])
        errs = validator.validate(deck, check_user_constraints=False)
        assert errs == [], f"Meta opponent {opp.id} invalid in Standard: {errs}"
        adapter_path = ARTIFACTS / "models" / "model-v74-ppo" / f"scorer-adapter-{opp.leader.lower()}.json"
        assert adapter_path.is_file(), f"Missing specialist adapter for {opp.leader}: {adapter_path}"

    # Mirror weight integration & self-leader deduplication
    mirror = cat.default_community_deck("OP18-060")
    assert mirror is not None
    eff = build_effective_meta(opps, "OP18-060", True, 0.12, mirror.cards)
    assert abs(sum(o.weight for o in eff) - 1.0) < 1e-9
    self_entries = [o for o in eff if o.leader == "OP18-060"]
    assert len(self_entries) == 1
    assert self_entries[0].is_mirror is True
    assert abs(self_entries[0].weight - 0.12) < 1e-9

    eff_no_mirror = build_effective_meta(opps, "OP18-060", False, 0.0, mirror.cards)
    assert abs(sum(o.weight for o in eff_no_mirror) - 1.0) < 1e-9
    assert [o for o in eff_no_mirror if o.leader == "OP18-060"] == []

    for name in ("quick", "standard", "deep"):
        p = load_preset(name, DEFAULT_PRESETS_PATH)
        assert p.name == name
        assert p.heldout_seeds > 0


def test_repair_combined_constraints_stress_50_seeds():
    cat = _catalog()
    cases: list[tuple[str, ConstraintsConfig]] = [
        ("OP18-060", ConstraintsConfig(min_2k_counters=12, min_copies_per_card=2)),
        ("OP09-042", ConstraintsConfig(min_2k_counters=12, min_copies_per_card=2)),
        ("OP18-060", ConstraintsConfig(min_2k_counters=12, max_unique_cards=14)),
        ("OP09-042", ConstraintsConfig(min_2k_counters=12, max_unique_cards=14)),
        (
            "OP18-060",
            ConstraintsConfig(
                min_2k_counters=12,
                min_copies_per_card=2,
                max_unique_cards=14,
                locked_cards={"OP18-083": 4},
            ),
        ),
        ("OP18-060", ConstraintsConfig(max_non_counters=8)),
        ("OP09-042", ConstraintsConfig(max_non_counters=8)),
        ("OP09-042", ConstraintsConfig(max_non_counters=10, max_unique_cards=14)),
        (
            "OP18-060",
            ConstraintsConfig(
                min_copies_per_card=2,
                max_unique_cards=14,
                max_non_counters=10,
                min_2k_counters=12,
            ),
        ),
        (
            "OP09-042",
            ConstraintsConfig(
                min_copies_per_card=2,
                max_unique_cards=14,
                max_non_counters=10,
                min_2k_counters=12,
            ),
        ),
    ]
    for leader_id, constraints in cases:
        validator = DeckValidator(cat, constraints=constraints)
        pool = validator.legal_pool(leader_id)
        for seed in range(50):
            rng = random.Random(1000 + seed)
            deck = validator.sample_random_deck(leader_id, rng, pool=pool)
            errs = validator.validate(deck)
            assert errs == [], (
                f"Failed {leader_id} seed={seed} constraints={constraints}: {errs}"
            )


def test_repair_upfront_feasibility_value_errors():
    import pytest

    cat = _catalog()
    # OP09-042 has no copy_limit != 4 cards -> min_copies_per_card=4 is infeasible
    v_op09_base = DeckValidator(cat)
    pool_op09 = v_op09_base.legal_pool("OP09-042")
    if all(c.copy_limit == 4 for c in pool_op09):
        v_infeas = DeckValidator(cat, constraints=ConstraintsConfig(min_copies_per_card=4))
        with pytest.raises(ValueError, match="mathematically infeasible"):
            v_infeas.repair("OP09-042", {}, random.Random(1), pool=pool_op09)
    else:
        # Fallback: construct a synthetic pool containing only copy_limit=4 cards
        four_only = [c for c in pool_op09 if c.copy_limit == 4]
        v_infeas = DeckValidator(cat, constraints=ConstraintsConfig(min_copies_per_card=4))
        with pytest.raises(ValueError, match="mathematically infeasible"):
            v_infeas.repair("OP09-042", {}, random.Random(1), pool=four_only)

    # min_copies_per_card=5 exceeds 4-copy limit
    v_five = DeckValidator(cat, constraints=ConstraintsConfig(min_copies_per_card=5))
    with pytest.raises(ValueError, match="min_copies_per_card=5"):
        v_five.repair("OP09-042", {}, random.Random(1))

    # Locked card exceeding copy_limit raises ValueError instead of silently clamping
    v_over = DeckValidator(cat, constraints=ConstraintsConfig(locked_cards={"OP18-064": 5}))
    with pytest.raises(ValueError, match="copy_limit"):
        v_over.repair("OP18-060", {}, random.Random(1))

    # Locked cards forming a banned pair raise ValueError
    assert ("OP07-115", "EB04-058") in cat.banned_pairs or ("EB04-058", "OP07-115") in cat.banned_pairs
    # Pick a leader whose pool includes both cards of a banned pair, or verify with synthetic catalog
    pair_a, pair_b = cat.banned_pairs[0]
    from optcg_opt.legality import CardInfo

    def _mk(cn: str, cat_name: str = "character") -> CardInfo:
        return CardInfo(
            card_number=cn,
            name=cn,
            category=cat_name,
            cost=2 if cat_name != "leader" else None,
            power=3000,
            counter=1000 if cat_name != "leader" else None,
            colors=("Red",),
            types=("Test",),
            attribute="Strike",
            keywords=(),
            don_requirement=0,
            has_trigger=False,
            copy_limit=4,
            standard_legal=True,
            standard_reason="",
            banned=False,
            event_restricted=False,
            deck_type_restriction="",
            deck_event_cost_limit=None,
            deck_cost_limit=None,
        )

    syn_cards = {"L-SYN": _mk("L-SYN", "leader"), pair_a: _mk(pair_a), pair_b: _mk(pair_b)}
    for i in range(15):
        cn = f"S-{i:03d}"
        syn_cards[cn] = _mk(cn)
    syn_cat = CardCatalog(syn_cards, frozenset(), ((pair_a, pair_b),), {}, [])
    v_pair = DeckValidator(syn_cat, constraints=ConstraintsConfig(locked_cards={pair_a: 1, pair_b: 1}))
    with pytest.raises(ValueError, match="banned pair"):
        v_pair.repair("L-SYN", {}, random.Random(1))

    # Locked card conflicting with leader raises ValueError
    syn_cat_ldr = CardCatalog(syn_cards, frozenset(), (("L-SYN", pair_a),), {}, [])
    v_ldr_pair = DeckValidator(syn_cat_ldr, constraints=ConstraintsConfig(locked_cards={pair_a: 1}))
    with pytest.raises(ValueError, match="banned pair"):
        v_ldr_pair.repair("L-SYN", {}, random.Random(1))

