"""Tests for PFSP weighting, sharp opponent sampling, variant rotation, torch.compile fallback, and counter-adaptation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

import optcg_opt.model as model_mod
from optcg_opt.config import MetaOpponent, PPOLoRAConfig
from optcg_opt.env import NativeRustEnv
from optcg_opt.evaluator import (
    EvalResult,
    PairedEvaluator,
    _resolve_variant_decks,
    format_replay_jsonl,
)
from optcg_opt.legality import CardCatalog
from optcg_opt.model import (
    CompactScorerPyTorch,
    LoadedPackMeta,
    maybe_compile_model,
    score_decisions_batch,
)
from optcg_opt.opponent_pool import enrich_meta_opponents_with_variants
from optcg_opt.ppo_lora import (
    _sample_sharp_action,
    compute_pfsp_weights,
    run_counter_adaptation_stress_test,
    train_ppo_lora_pilot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / ".cache" / "artifacts"
PACK_PATH = ARTIFACTS / "models" / "model-v74-ppo" / "scorer-model.json"
ADAPTERS_DIR = ARTIFACTS / "models" / "model-v74-ppo"


def _make_env(workers: int = 1) -> NativeRustEnv:
    return NativeRustEnv(
        lib_path=ARTIFACTS / "libopen_optcg_native.so",
        bundle_path=ARTIFACTS / "mechanics-bundle.json",
        assets_path=ARTIFACTS / "compact-assets.json",
        workers=workers,
    )


def _tiny_model() -> CompactScorerPyTorch:
    model = CompactScorerPyTorch(
        cards=8,
        d=16,
        layers=1,
        heads=2,
    )
    torch.manual_seed(0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "bias" in name:
                param.zero_()
            elif "norm" in name:
                param.fill_(1.0)
            else:
                param.normal_(mean=0.0, std=0.02)
    return model


def test_compute_pfsp_weights_prioritizes_hard_opponents_and_handles_edge_cases():
    # Empty inputs
    empty = compute_pfsp_weights(np.array([], dtype=np.float64), [], {})
    assert empty.shape == (0,)

    # Length mismatch
    with pytest.raises(ValueError, match="base_weights length"):
        compute_pfsp_weights(np.array([1.0, 2.0]), ["A"], {})

    # Lower WR gets strictly higher weight than higher WR on equal base weight
    base = np.array([0.5, 0.5], dtype=np.float64)
    w = compute_pfsp_weights(
        base,
        ["hard", "easy"],
        {"hard": 0.2, "easy": 0.8},
        pfsp_alpha=0.5,
        pfsp_power=2.0,
    )
    assert math.isclose(float(w.sum()), 1.0, rel_tol=1e-9)
    assert w[0] > w[1]

    # pfsp_alpha=0 returns normalized base weights unchanged
    base_unnorm = np.array([3.0, 1.0], dtype=np.float64)
    w_base = compute_pfsp_weights(
        base_unnorm,
        ["hard", "easy"],
        {"hard": 0.0, "easy": 1.0},
        pfsp_alpha=0.0,
        pfsp_power=2.0,
    )
    assert np.allclose(w_base, np.array([0.75, 0.25]))

    # All-zero / non-finite base weights fall back safely to uniform
    w_zero = compute_pfsp_weights(
        np.array([0.0, float("nan"), -1.0]),
        ["a", "b", "c"],
        {"a": float("nan"), "b": 0.5, "c": 0.5},
        pfsp_alpha=1.0,
        pfsp_power=2.0,
    )
    assert math.isclose(float(w_zero.sum()), 1.0, rel_tol=1e-9)
    assert np.allclose(w_zero, np.full((3,), 1.0 / 3.0))


def test_sample_sharp_action_greedy_and_low_temperature():
    probs = np.array([0.1, 0.25, 0.55, 0.1], dtype=np.float32)

    # Single or empty action always returns 0
    assert _sample_sharp_action(np.array([1.0]), greedy_prob=0.0, temperature=1.0, rng=np.random.default_rng(0)) == 0
    assert _sample_sharp_action(np.array([]), greedy_prob=0.0, temperature=1.0, rng=np.random.default_rng(0)) == 0

    # greedy_prob=1.0 always picks exact argmax
    rng = np.random.default_rng(123)
    for _ in range(50):
        assert _sample_sharp_action(probs, greedy_prob=1.0, temperature=1.0, rng=rng) == 2

    # temperature <= 1e-4 always picks argmax even with greedy_prob=0.0
    rng_cold = np.random.default_rng(456)
    for _ in range(50):
        assert _sample_sharp_action(probs, greedy_prob=0.0, temperature=0.0, rng=rng_cold) == 2

    # temperature=0.3 concentrates mass sharply on argmax compared to T=1.0 / raw probs
    n_draws = 4000
    rng_sharp = np.random.default_rng(999)
    sharp_draws = [
        _sample_sharp_action(probs, greedy_prob=0.0, temperature=0.3, rng=rng_sharp)
        for _ in range(n_draws)
    ]
    argmax_rate = sum(1 for a in sharp_draws if a == 2) / n_draws
    # Expected theoretical probability for [0.1,0.25,0.55,0.1]^(1/0.3): > 0.90 vs raw 0.55
    assert argmax_rate > 0.85

    # NaN / zero probabilities do not crash
    safe = _sample_sharp_action(
        np.array([float("nan"), 0.0, 0.0], dtype=np.float64),
        greedy_prob=0.0,
        temperature=0.4,
        rng=np.random.default_rng(1),
    )
    assert safe in (0, 1, 2)


def test_paired_evaluator_variant_split_rotation_without_extra_games():
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None

    v_train_0 = {"OP13-004": 4, "OP01-006": 4}
    v_train_1 = {"OP13-004": 4, "OP01-016": 4}
    v_blind_0 = {"OP13-004": 4, "OP02-004": 4}
    v_blind_1 = {"OP13-004": 4, "OP03-001": 4}
    base_cards = {"OP13-004": 4}

    opp = MetaOpponent(
        id="OP13-004#0",
        name="Sabo",
        leader="OP13-004",
        weight=1.0,
        cards=base_cards,
        variant_decks=[v_train_0, v_train_1],
        blind_variant_decks=[v_blind_0, v_blind_1],
    )
    opp_no_variants = MetaOpponent(id="OP13-004#1", name="Plain", leader="OP13-004", weight=1.0, cards=base_cards)
    assert _resolve_variant_decks(opp, "train") == [v_train_0, v_train_1]
    assert _resolve_variant_decks(opp, "blind") == [v_blind_0, v_blind_1]
    assert _resolve_variant_decks(opp_no_variants, "blind") == [base_cards]

    with _make_env() as env:
        ev = PairedEvaluator(
            env,
            cat,
            PACK_PATH,
            ADAPTERS_DIR,
            [opp],
            device=torch.device("cpu"),
            batch_size=8,
        )

        def _capture_specs(variant_split: str) -> tuple[list[dict], int]:
            seen: list[dict] = []

            def _fake_reset(specs):
                seen.extend(specs)
                return [
                    {"id": s["id"], "done": True, "truncated": False, "winner": "p1", "turn": 4}
                    for s in specs
                ]

            with patch.object(env, "reset", side_effect=_fake_reset):
                res = ev.evaluate_many(
                    [deck],
                    total_seeds=4,
                    seed_prefix="vtest",
                    variant_split=variant_split,
                )
            return seen, res[0].total_games

        train_specs, train_games = _capture_specs("train")
        blind_specs, blind_games = _capture_specs("blind")

        # 4 seeds * 2 seats = 8 games regardless of number of variants
        assert train_games == 8
        assert blind_games == 8
        assert len(train_specs) == 8
        assert len(blind_specs) == 8

        def _opp_card_sets(specs: list[dict]) -> list[frozenset[str]]:
            out: list[frozenset[str]] = []
            for s in specs:
                opp_deck = s["p2Deck"] if s["p2"] == opp.id else s["p1Deck"]
                cards_field = opp_deck["cards"]
                out.append(frozenset(cards_field.keys() if isinstance(cards_field, dict) else cards_field))
            return out

        train_sets = _opp_card_sets(train_specs)
        blind_sets = _opp_card_sets(blind_specs)
        # Paired p1/p2 seats for each seed share the same variant, rotating across seeds 0,1,2,3
        expected_train = [frozenset(v_train_0), frozenset(v_train_1)]
        expected_blind = [frozenset(v_blind_0), frozenset(v_blind_1)]
        for s_idx in range(4):
            assert train_sets[2 * s_idx] == train_sets[2 * s_idx + 1] == expected_train[s_idx % 2]
            assert blind_sets[2 * s_idx] == blind_sets[2 * s_idx + 1] == expected_blind[s_idx % 2]


def test_maybe_compile_model_cpu_noop_and_cuda_error_fallback(capsys):
    model = _tiny_model()

    # CPU returns model unchanged even when use_compile=True
    with patch.object(torch, "compile") as mock_compile:
        out_cpu = maybe_compile_model(model, torch.device("cpu"), use_compile=True)
    assert out_cpu is model
    mock_compile.assert_not_called()

    # Mocked CUDA compile raising RuntimeError falls back gracefully and warns once
    prev_flag = model_mod._COMPILE_WARNING_EMITTED
    model_mod._COMPILE_WARNING_EMITTED = False
    try:
        with patch.object(torch, "compile", side_effect=RuntimeError("no triton")):
            out1 = maybe_compile_model(model, torch.device("cuda"), use_compile=True)
            out2 = maybe_compile_model(model, torch.device("cuda"), use_compile=True)
        assert out1 is model
        assert out2 is model
        captured = capsys.readouterr().out
        assert captured.count("falling back to eager") == 1
    finally:
        model_mod._COMPILE_WARNING_EMITTED = prev_flag


def test_run_counter_adaptation_stress_test_smoke():
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    champ_deck = cat.default_community_deck("OP18-060")
    opp_deck = cat.default_community_deck("OP13-004")
    assert champ_deck is not None and opp_deck is not None

    opps = [
        MetaOpponent(
            id="MIRROR:OP18-060",
            name="Mirror",
            leader="OP18-060",
            weight=0.9,
            cards=dict(champ_deck.cards),
            is_mirror=True,
        ),
        MetaOpponent(
            id="OP13-004#0",
            name="Sabo",
            leader="OP13-004",
            weight=0.5,
            cards=dict(opp_deck.cards),
            is_mirror=False,
        ),
    ]

    with _make_env() as env:
        ev = PairedEvaluator(
            env,
            cat,
            PACK_PATH,
            ADAPTERS_DIR,
            opps,
            device=torch.device("cpu"),
            batch_size=4,
        )
        # top_k=0 returns empty result immediately
        assert run_counter_adaptation_stress_test(
            env=env,
            evaluator=ev,
            champion=champ_deck,
            champion_model=None,
            champion_meta=None,
            top_k=0,
        ) == {"tested": 0, "rows": []}

        # Tiny smoke run
        report = run_counter_adaptation_stress_test(
            env=env,
            evaluator=ev,
            champion=champ_deck,
            champion_model=None,
            champion_meta=None,
            top_k=1,
            adapt_iters=1,
            decisions_per_iter=1,
            eval_seeds=1,
            seed_prefix="counter-smoke",
            rng_seed=11,
        )
        assert report["tested"] == 1
        assert len(report["rows"]) == 1
        row = report["rows"][0]
        assert row["opponent_id"] == "OP13-004#0"
        assert row["opponent_name"] == "Sabo"
        assert row["leader"] == "OP13-004"
        assert 0.0 <= row["before_wr"] <= 1.0
        assert 0.0 <= row["after_wr"] <= 1.0
        assert math.isclose(row["delta_wr"], row["after_wr"] - row["before_wr"], abs_tol=1e-9)
        assert row["games"] == 2


def test_enrich_meta_opponents_preserves_explicit_cards_for_catalog_id():
    catalog = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    custom_cards = {"OP09-001": 4, "OP09-002": 4}
    opp = MetaOpponent(
        id="OP09-042#0",
        name="Buggy Champion",
        leader="OP09-042",
        weight=0.5,
        cards=custom_cards,
        is_mirror=False,
    )
    enriched = enrich_meta_opponents_with_variants([opp], catalog, train_k=4, blind_k=3)
    assert len(enriched) == 1
    assert enriched[0].cards == custom_cards
    assert enriched[0].variant_decks == [custom_cards]
    assert enriched[0].blind_variant_decks == [custom_cards]
    assert enriched[0].variant_labels == ["Buggy Champion"]
    assert enriched[0].blind_variant_labels == ["Buggy Champion"]


def test_resolve_variant_decks_blind_falls_back_to_train_variants():
    v_train = [{"OP13-004": 4, "OP01-006": 4}, {"OP13-004": 4, "OP01-016": 4}]
    base_cards = {"OP13-004": 4}

    opp_none = MetaOpponent(
        id="OP13-004#0",
        name="NoBlind",
        leader="OP13-004",
        weight=1.0,
        cards=base_cards,
        variant_decks=v_train,
        blind_variant_decks=None,
    )
    opp_empty = MetaOpponent(
        id="OP13-004#1",
        name="EmptyBlind",
        leader="OP13-004",
        weight=1.0,
        cards=base_cards,
        variant_decks=v_train,
        blind_variant_decks=[],
    )
    assert _resolve_variant_decks(opp_none, "blind") == v_train
    assert _resolve_variant_decks(opp_empty, "blind") == v_train


def test_format_replay_jsonl_emits_simulated_variant_when_opp_cards_none():
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    cand = cat.default_community_deck("OP18-060")
    assert cand is not None
    variant_cards = {"OP13-004": 4, "OP01-006": 4}
    opp = MetaOpponent(
        id="OP13-004#0",
        name="Sabo",
        leader="OP13-004",
        weight=1.0,
        cards=None,
        variant_decks=[variant_cards],
    )
    for cand_seat, opp_seat in (("p1", "p2"), ("p2", "p1")):
        text = format_replay_jsonl(
            cand_deck=cand,
            opp=opp,
            cand_seat=cand_seat,
            seed="rep-1",
            winner=cand_seat,
            raw_trace={"actions": [], "rules": {}},
            opp_cards=variant_cards,
        )
        header = json.loads(text.splitlines()[0])
        assert header["config"][f"{opp_seat}CustomDeck"] == {
            "id": opp.id,
            "leader": opp.leader,
            "cards": variant_cards,
        }

    # Verify evaluate_many threads job["opp_cards"] through to captured replay traces
    with _make_env() as env:
        ev = PairedEvaluator(
            env,
            cat,
            PACK_PATH,
            ADAPTERS_DIR,
            [opp],
            device=torch.device("cpu"),
            batch_size=4,
        )

        def _fake_reset(specs):
            return [
                {
                    "id": s["id"],
                    "done": True,
                    "truncated": False,
                    "winner": "p1",
                    "turn": 3,
                    "trace": {"actions": [], "rules": {}},
                }
                for s in specs
            ]

        with patch.object(env, "reset", side_effect=_fake_reset):
            res = ev.evaluate_many([cand], total_seeds=1, seed_prefix="repv", record_traces_count=1)
        assert len(res[0].traces) == 1
        trace = res[0].traces[0]
        opp_seat = "p2" if trace.cand_seat == "p1" else "p1"
        header = json.loads(trace.jsonl_text.splitlines()[0])
        assert header["config"][f"{opp_seat}CustomDeck"]["cards"] == variant_cards


def test_maybe_compile_model_default_mode_and_lazy_forward_fallback(capsys):
    eager = _tiny_model()
    captured_kwargs: dict[str, object] = {}

    class _CompiledProxy(torch.nn.Module):
        def __init__(self, mod: CompactScorerPyTorch) -> None:
            super().__init__()
            self._orig_mod = mod
            self.globs = mod.globs
            self.card_nums = mod.card_nums
            self.opts = mod.opts

        def forward(self, batch):
            raise RuntimeError("cuda graph pointer crash")

    def _fake_compile(mod, **kwargs):
        captured_kwargs.update(kwargs)
        return _CompiledProxy(mod)

    with patch.object(torch, "compile", side_effect=_fake_compile):
        compiled = maybe_compile_model(eager, torch.device("cuda"), use_compile=True)
    assert captured_kwargs.get("mode") == "default"
    assert compiled is not eager

    decision = {
        "compact": {
            "global": np.zeros((eager.globs,), dtype=np.float32),
            "cards": np.zeros((1, 2 + eager.card_nums), dtype=np.float32),
            "options": np.zeros((2, 5 + eager.opts), dtype=np.float32),
        }
    }
    meta = LoadedPackMeta(cards=[], config={}, source="test", compact_version=10, play_payoff=False)
    prev_flag = model_mod._COMPILE_FALLBACK_WARNING_EMITTED
    model_mod._COMPILE_FALLBACK_WARNING_EMITTED = False
    try:
        probs1, vals1 = score_decisions_batch(
            compiled,  # type: ignore[arg-type]
            meta,
            [decision, decision],
            device=torch.device("cpu"),
            chunk_size=1,
            use_amp=False,
        )
        probs2, vals2 = score_decisions_batch(
            compiled,  # type: ignore[arg-type]
            meta,
            [decision],
            device=torch.device("cpu"),
            chunk_size=1,
            use_amp=False,
        )
        assert len(probs1) == 2 and vals1.shape == (2,)
        assert len(probs2) == 1 and vals2.shape == (1,)
        assert np.all(np.isfinite(probs1[0])) and np.all(np.isfinite(vals1))
        out = capsys.readouterr().out
        assert out.count("falling back to eager _orig_mod") == 1
    finally:
        model_mod._COMPILE_FALLBACK_WARNING_EMITTED = prev_flag


def test_compact_scorer_forward_clamps_out_of_range_indices():
    model = _tiny_model()
    model.eval()
    B, C, K = 2, 8, 4
    batch = {
        "glob": torch.zeros((B, model.globs), dtype=torch.float32),
        "card_idx": torch.tensor([[[999, 999]] * C] * B, dtype=torch.int32),
        "card_num": torch.zeros((B, C, model.card_nums), dtype=torch.float32),
        "card_mask": torch.ones((B, C), dtype=torch.bool),
        "sequence": torch.full((B, C), 999, dtype=torch.int32),
        "option_idx": torch.tensor([[[999, 999, 999, 999, 999, 999]] * K] * B, dtype=torch.int32),
        "option_num": torch.zeros((B, K, model.opts), dtype=torch.float32),
        "option_mask": torch.ones((B, K), dtype=torch.bool),
    }
    with torch.inference_mode():
        logits, values = model(batch)
    assert logits.shape == (B, K)
    assert values.shape == (B,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()


def test_sample_sharp_action_sanitizes_nan_and_inf_before_argmax():
    rng = np.random.default_rng(7)
    assert _sample_sharp_action(
        np.array([float("nan"), 0.2, 0.8], dtype=np.float64),
        greedy_prob=1.0,
        temperature=0.4,
        rng=rng,
    ) == 2
    assert _sample_sharp_action(
        np.array([float("nan"), 0.7, 0.3], dtype=np.float64),
        greedy_prob=0.0,
        temperature=0.0,
        rng=rng,
    ) == 1
    assert _sample_sharp_action(
        np.array([float("inf"), 0.2, 0.8], dtype=np.float64),
        greedy_prob=1.0,
        temperature=0.4,
        rng=rng,
    ) == 2


def test_run_counter_adaptation_stress_test_without_variants_or_cards():
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    champ_deck = cat.default_community_deck("OP18-060")
    assert champ_deck is not None

    opp = MetaOpponent(
        id="OP13-004#0",
        name="Sabo",
        leader="OP13-004",
        weight=0.8,
        cards=None,
        variant_decks=None,
        is_mirror=False,
    )

    with _make_env() as env:
        ev = PairedEvaluator(
            env,
            cat,
            PACK_PATH,
            ADAPTERS_DIR,
            [opp],
            device=torch.device("cpu"),
            batch_size=4,
        )
        # Seed cache to confirm champion_model=None isolates champion copy and offloads cache
        cached_model, _ = ev.get_specialist("OP18-060")
        with (
            patch.object(ev, "offload_specialists_to_cpu", wraps=ev.offload_specialists_to_cpu) as off_mock,
            patch("optcg_opt.ppo_lora.load_compact_pack", wraps=model_mod.load_compact_pack) as load_mock,
        ):
            report = run_counter_adaptation_stress_test(
                env=env,
                evaluator=ev,
                champion=champ_deck,
                champion_model=None,
                champion_meta=None,
                top_k=1,
                adapt_iters=1,
                decisions_per_iter=1,
                eval_seeds=1,
                seed_prefix="counter-novar",
                rng_seed=19,
            )
        assert report["tested"] == 1
        assert report["rows"][0]["opponent_id"] == "OP13-004#0"
        assert report["rows"][0]["games"] == 2
        assert off_mock.call_count >= 2
        assert load_mock.call_count >= 1
        assert cached_model is not None


def test_train_ppo_lora_pilot_requires_nonzero_pairs_and_finishes_early_stop_progress(tmp_path: Path):
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None

    opp = MetaOpponent(
        id="OP13-004#0",
        name="Sabo",
        leader="OP13-004",
        weight=1.0,
        cards=None,
        is_mirror=False,
    )
    progress_calls: list[tuple[int, int, dict]] = []

    with _make_env() as env:
        ev = PairedEvaluator(
            env,
            cat,
            PACK_PATH,
            ADAPTERS_DIR,
            [opp],
            device=torch.device("cpu"),
            batch_size=4,
        )
        cfg = PPOLoRAConfig(
            iterations=6,
            decisions_per_iter=1,
            games_per_batch=1,
            minibatch=1,
            microbatch=1,
            eval_seeds=1,
            ppo_epochs=1,
            early_stop_patience=1,
        )
        empty_eval = EvalResult(deck=deck, weighted_wr=0.0, weighted_se=0.0, ci95_low=0.0, ci95_high=0.0, total_games=0, total_truncated=0)
        with (
            patch(
                "optcg_opt.ppo_lora._collect_rollout",
                return_value=([], {"decisions": 0.0, "games_finished": 0.0, "games_truncated": 0.0, "rollout_wr": 0.0, "per_opp_wr": {}}),
            ),
            patch.object(ev, "evaluate_many", return_value=[empty_eval]),
        ):
            report = train_ppo_lora_pilot(
                env=env,
                evaluator=ev,
                leader_id="OP18-060",
                candidate_decks=[deck],
                init_adapter_path=None,
                out_dir=tmp_path / "ppo_guard",
                cfg=cfg,
                seed_prefix="guard-zero",
                rng_seed=3,
                on_iter=lambda done_it, total_it, entry: progress_calls.append((done_it, total_it, entry)),
            )

    assert report["pilot_pairs"] == 0
    assert report["promoted"] is False
    assert report["promoted_adapter_path"] is None
    assert report["early_stopped"] is True
    assert progress_calls[-1][0] == cfg.iterations
    assert progress_calls[-1][1] == cfg.iterations
    assert progress_calls[-1][2].get("early_stopped") is True

