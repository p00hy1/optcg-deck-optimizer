"""Tests for NativeRustEnv dynamic inline deck support, paired-seed determinism, and traces."""

from __future__ import annotations

from pathlib import Path

from optcg_opt.env import NativeRustEnv, make_paired_specs
from optcg_opt.legality import CardCatalog, Deck

ARTIFACTS = Path(__file__).resolve().parents[1] / ".cache" / "artifacts"


def _make_env() -> NativeRustEnv:
    return NativeRustEnv(
        lib_path=ARTIFACTS / "libopen_optcg_native.so",
        bundle_path=ARTIFACTS / "mechanics-bundle.json",
        assets_path=ARTIFACTS / "compact-assets.json",
        workers=2,
    )


def test_dynamic_inline_deck_plays_full_game_with_trace():
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None

    pack_path = ARTIFACTS / "models" / "model-v74-ppo" / "scorer-model.json"
    adapter_path = ARTIFACTS / "models" / "model-v74-ppo" / "scorer-adapter-op18-060.json"

    with _make_env() as env:
        p1_scorer = env.load_scorer(pack_path, adapter_path)
        p2_scorer = env.load_scorer(pack_path)
        specs = make_paired_specs(
            deck,
            "OP13-004#0",
            ["dyn-test-seed-1"],
            p1_frozen=p1_scorer,
            p2_frozen=p2_scorer,
            record=True,
        )
        # Both seats frozen -> reset() plays each game straight to completion!
        results = env.reset(specs)
        assert len(results) == 2
        for res in results:
            assert "error" not in res, f"Engine error: {res.get('error')}"
            assert res["done"] is True
            assert res["turn"] >= 1
            assert res["winner"] in ("p1", "p2")
            trace = res["trace"]
            assert "rules" in trace and "timeLimit" in trace
            assert len(trace["actions"]) > 0
        assert results[0]["starting"] == "p1"
        assert results[1]["starting"] == "p1"


def test_paired_seed_determinism_preserves_opponent_opening_state():
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck_a = cat.default_community_deck("OP18-060")
    assert deck_a is not None
    # Mutated deck with identical leader seedKey
    deck_b = deck_a.copy()
    deck_b.cards["OP18-093"] = deck_b.cards.get("OP18-093", 0) + 1
    deck_b.cards["OP18-065"] = max(0, deck_b.cards.get("OP18-065", 1) - 1)
    deck_b = Deck(leader=deck_b.leader, cards=deck_b.cards)
    assert deck_b.total_cards() == 50

    with _make_env() as env:
        spec_a = {
            "id": 1,
            "p1": "OP13-004#0",
            "p2": deck_a.short_id(),
            "p2Deck": deck_a.to_deck_asset(seed_key="OP18-060"),
            "seed": "pair-det-seed-7",
            "startingPlayer": "p1",
        }
        spec_b = {
            "id": 2,
            "p1": "OP13-004#0",
            "p2": deck_b.short_id(),
            "p2Deck": deck_b.to_deck_asset(seed_key="OP18-060"),
            "seed": "pair-det-seed-7",
            "startingPlayer": "p1",
        }
        res_a, res_b = env.reset([spec_a, spec_b])
        assert res_a["seat"] == "p1" and res_b["seat"] == "p1"
        # Opponent (p1) starting hand / compact global / p1 card rows must match identically!
        assert (res_a["compact"]["global"] == res_b["compact"]["global"]).all()
        hand_a = sorted(tuple(r[:2].tolist()) for r in res_a["compact"]["cards"] if int(r[1]) == 1)
        hand_b = sorted(tuple(r[:2].tolist()) for r in res_b["compact"]["cards"] if int(r[1]) == 1)
        assert hand_a == hand_b and len(hand_a) > 0
