"""Tests for paired_difference, crossover, mutation, and search utilities."""

from __future__ import annotations

import math
import random
from pathlib import Path

from optcg_opt.analysis import human_vs_champion_diff, paired_difference
from optcg_opt.legality import CardCatalog, DeckValidator
from optcg_opt.search import build_initial_population, crossover_decks, mutate_deck

ARTIFACTS = Path(__file__).resolve().parents[1] / ".cache" / "artifacts"


def test_paired_difference_exact_math():
    a = {"g0": 1, "g1": 1, "g2": 0, "g3": 1, "only_a": 1}
    b = {"g0": 0, "g1": 1, "g2": 0, "g3": 0, "only_b": 0}
    res = paired_difference(a, b)
    # shared diffs: [1, 0, 0, 1] -> mean=0.5, sample var=1/3, se=sqrt(1/12)
    assert res.n_pairs == 4
    assert res.wins_a_only == 2
    assert res.wins_b_only == 0
    assert math.isclose(res.delta, 0.5, rel_tol=1e-9)
    assert math.isclose(res.se, math.sqrt((1.0 / 3.0) / 4.0), rel_tol=1e-9)
    assert math.isclose(res.z_score, res.delta / res.se, rel_tol=1e-9)


def test_crossover_mutation_and_initial_pop_always_legal():
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    validator = DeckValidator(cat)
    pool = validator.legal_pool("OP18-060")
    rng = random.Random(7)
    weights = {c.card_number: 1.0 for c in pool}
    scores = {c.card_number: rng.uniform(-0.1, 0.1) for c in pool}

    pop = build_initial_population("OP18-060", 10, validator, scores, rng)
    assert len(pop) == 10
    for d in pop:
        assert validator.validate(d) == []

    # Crossover & mutations stay strictly legal across 25 trials
    for _ in range(25):
        p1, p2 = rng.sample(pop, 2)
        child = crossover_decks(p1, p2, validator, rng, pool, weights)
        assert validator.validate(child) == []
        mut = mutate_deck(child, validator, rng, pool, weights)
        assert validator.validate(mut) == []


def test_human_vs_champion_diff():
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    human = cat.default_community_deck("OP18-060")
    assert human is not None
    champ = human.copy()
    champ.cards["OP18-093"] += 1
    champ.cards["OP18-065"] = max(0, champ.cards.get("OP18-065", 1) - 1)
    if champ.cards.get("OP18-065", 0) == 0:
        champ.cards.pop("OP18-065", None)
    diff = human_vs_champion_diff(champ, human, cat)
    assert diff["has_human_baseline"] is True
    assert diff["shared_cards"] == 49
    assert math.isclose(diff["overlap_pct"], 49 / 50, rel_tol=1e-9)
    assert any(r["card_id"] == "OP18-093" and r["delta"] == 1 for r in diff["diff_rows"])
