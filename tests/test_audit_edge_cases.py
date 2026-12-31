"""Comprehensive regression tests for audited edge cases across model, evaluator, ppo_lora, env, and setup_engine."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from optcg_opt.config import MetaOpponent, PPOLoRAConfig
from optcg_opt.env import (
    _FLAG_HAS_COMPACT,
    _FLAG_HAS_PRIV,
    NativeRustEnv,
    _CResultEntry,
    _decode_c_entry,
)
from optcg_opt.evaluator import (
    PairedEvaluator,
    _select_balanced_traces,
    allocate_seeds_by_weight,
)
from optcg_opt.legality import CardCatalog, Deck
from optcg_opt.model import (
    OPTION_INDEX,
    OPTION_ROW_COLUMN,
    CompactScorerPyTorch,
    add_lora_to_model,
    collate_decisions,
    export_lora_adapter,
    load_compact_pack,
    score_decisions_batch,
)
from optcg_opt.ppo_lora import (
    PPOTrajectorySample,
    _collect_rollout,
    build_trainable_pilot,
    ppo_update_epoch,
    train_ppo_lora_pilot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / ".cache" / "artifacts"
PACK_PATH = ARTIFACTS / "models" / "model-v74-ppo" / "scorer-model.json"
ADAPTERS_DIR = ARTIFACTS / "models" / "model-v74-ppo"
ADAPTER_OP18_060 = ADAPTERS_DIR / "scorer-adapter-op18-060.json"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import setup_engine


def _make_env(workers: int = 1) -> NativeRustEnv:
    return NativeRustEnv(
        lib_path=ARTIFACTS / "libopen_optcg_native.so",
        bundle_path=ARTIFACTS / "mechanics-bundle.json",
        assets_path=ARTIFACTS / "compact-assets.json",
        workers=workers,
    )


def _sample_opps(n: int = 2) -> list[MetaOpponent]:
    all_opps = [
        MetaOpponent(id="OP13-004#0", name="Sabo", leader="OP13-004", weight=0.4),
        MetaOpponent(id="OP18-021#0", name="Franky", leader="OP18-021", weight=0.3),
        MetaOpponent(id="OP18-079#0", name="Spandam", leader="OP18-079", weight=0.2),
        MetaOpponent(id="OP18-001#0", name="Karoo", leader="OP18-001", weight=0.1),
    ]
    return all_opps[:n]


def _make_synthetic_decision(n_opts: int, n_cards: int = 2, globs: int = 47, c_nums: int = 38, opts: int = 127) -> dict:
    cards = np.zeros((n_cards, 2 + c_nums), dtype=np.float32)
    if n_cards > 0:
        cards[0, 0] = 0.0
        cards[0, 1] = 0.0
    if n_cards > 1:
        cards[1, 0] = 1.0
        cards[1, 1] = 4.0
    options = np.zeros((n_opts, OPTION_INDEX + opts), dtype=np.float32)
    for i in range(n_opts):
        options[i, 0] = 0.0
        options[i, 1] = 0.0
        options[i, 2] = -1.0
        options[i, 3] = -1.0
        options[i, 4] = -1.0
        options[i, OPTION_INDEX + OPTION_ROW_COLUMN] = -1.0
    return {
        "compact": {
            "global": np.zeros((globs,), dtype=np.float32),
            "cards": cards,
            "options": options,
        }
    }


def _tiny_model() -> CompactScorerPyTorch:
    model = CompactScorerPyTorch(
        cards=16,
        d=32,
        layers=1,
        heads=4,
        leader_adaln=True,
        opp_leader_adaln=True,
    )
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "bias" in name or "adaln" in name:
                param.zero_()
            elif "norm" in name:
                param.fill_(1.0)
            else:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.02)
    return model


# ---------------------------------------------------------------------------
# model.py
# ---------------------------------------------------------------------------


def test_model_one_option_decision_and_zero_grad_leak():
    model = _tiny_model()
    add_lora_to_model(model, rank=4, alpha=8.0)
    model.train()
    meta_model, meta = load_compact_pack(PACK_PATH, None, device="cpu")
    del meta_model

    dec = _make_synthetic_decision(n_opts=1, n_cards=2, globs=model.globs, c_nums=model.card_nums, opts=model.opts)
    probs, vals = score_decisions_batch(
        model, meta, [dec], device=torch.device("cpu"), chunk_size=4, use_amp=True
    )
    assert model.training is True
    assert len(probs) == 1
    assert probs[0].shape == (1,)
    assert math.isclose(float(probs[0][0]), 1.0, rel_tol=1e-6)
    assert np.isfinite(vals[0])
    assert all(p.grad is None for p in model.parameters())


def test_score_decisions_batch_restores_train_mode_on_exception_and_clamps_chunk():
    model = _tiny_model()
    _, meta = load_compact_pack(PACK_PATH, None, device="cpu")
    dec = _make_synthetic_decision(n_opts=2, globs=model.globs, c_nums=model.card_nums, opts=model.opts)

    # chunk_size <= 0 must clamp safely
    probs, vals = score_decisions_batch(
        model, meta, [dec], device=torch.device("cpu"), chunk_size=0, use_amp=True
    )
    assert probs[0].shape == (2,)
    assert math.isclose(float(probs[0].sum()), 1.0, rel_tol=1e-5)
    assert np.isfinite(vals[0])

    # train mode restored even if forward raises
    model.train()
    with (
        patch.object(model, "forward", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        score_decisions_batch(model, meta, [dec], device=torch.device("cpu"), chunk_size=1)
    assert model.training is True


def test_collate_decisions_empty_and_narrow_options():
    dec_empty = {
        "compact": {
            "global": np.zeros((4,), dtype=np.float32),
            "cards": np.empty((0,), dtype=np.float32),
            "options": np.empty((0,), dtype=np.float32),
        }
    }
    # Narrow options array lacking OPTION_ROW_COLUMN
    dec_narrow = {
        "compact": {
            "global": np.zeros((4,), dtype=np.float32),
            "cards": np.zeros((1, 2), dtype=np.float32),
            "options": np.array([[0, 0, -1, -1, -1, 1.0, 2.0]], dtype=np.float32),
        }
    }
    batch = collate_decisions(
        [dec_empty, dec_narrow],
        device=torch.device("cpu"),
        expected_globs=47,
        expected_card_nums=38,
        expected_opts=127,
    )
    assert batch["option_mask"].shape == (2, 8)
    assert not bool(batch["option_mask"][0].any())
    assert int(batch["option_mask"][1].sum()) == 1
    assert int(batch["option_idx"][1, 0, 5]) == -1


def test_bind_env_card_rows_empty_negative_and_device_check():
    model = _tiny_model()
    model.bind_env_card_rows({}, ["CARD-A", "CARD-B"])
    assert model.env_to_pack is not None
    assert model.env_to_pack.shape == (1,)
    assert int(model.env_to_pack[0]) == model.unknown

    with pytest.raises(ValueError, match="Negative env card row"):
        model.bind_env_card_rows({"BAD": -1}, ["CARD-A"])

    # Verify _card handles non-empty mapping and out-of-range rows cleanly
    model.bind_env_card_rows({"CARD-B": 2, "NEW-CARD": 5}, ["CARD-A", "CARD-B"])
    rows = torch.tensor([-5, 0, 2, 5, 99], dtype=torch.long)
    out = model._card(rows)
    assert out.shape == (5, model.d)
    assert torch.equal(out[0], model.card.weight[model.unknown])
    assert torch.equal(out[2], model.card.weight[1])
    assert torch.equal(out[3], model.card.weight[model.unknown])
    assert torch.equal(out[4], model.card.weight[model.unknown])

    # Simulated device mismatch alignment inside _card
    model.env_to_pack = model.env_to_pack.clone()
    with patch.object(torch.Tensor, "to", wraps=model.env_to_pack.to):
        out2 = model._card(rows)
    assert torch.equal(out2, out)


def test_model_forward_float16_mask_finite():
    model = _tiny_model().to(dtype=torch.float16)
    dec = _make_synthetic_decision(n_opts=2, globs=model.globs, c_nums=model.card_nums, opts=model.opts)
    batch = collate_decisions(
        [dec],
        device=torch.device("cpu"),
        expected_globs=model.globs,
        expected_card_nums=model.card_nums,
        expected_opts=model.opts,
    )
    batch["glob"] = batch["glob"].half()
    batch["card_num"] = batch["card_num"].half()
    batch["option_num"] = batch["option_num"].half()
    # Cast embeddings/linears via standard float16 forward
    logits, values = model(batch)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()
    assert logits.dtype == torch.float32
    assert float(logits[0, 2].item()) == pytest.approx(-1e9, rel=1e-5)


# ---------------------------------------------------------------------------
# evaluator.py
# ---------------------------------------------------------------------------


def test_allocate_seeds_fewer_than_opponents_and_bad_weights():
    opps = [
        MetaOpponent(id=f"O{i}", name=f"Opp{i}", leader=f"OP01-00{i}", weight=w)
        for i, w in enumerate([float("nan"), float("inf"), -1.0, 0.7, 0.3, 0.0, 0.0, 0.0])
    ]
    alloc = allocate_seeds_by_weight(opps, total_seeds=3, seed_prefix="t")
    assert sum(len(v) for v in alloc.values()) == 3
    assert len(alloc["O3"]) >= 1
    assert len(alloc["O4"]) >= 1
    assert allocate_seeds_by_weight(opps, total_seeds=0, seed_prefix="t") == {}
    assert allocate_seeds_by_weight([], total_seeds=5, seed_prefix="t") == {}


def test_select_balanced_traces_selection_and_backfill():
    deck = Deck(leader="OP18-060", cards={"OP18-065": 4})
    opp_a = MetaOpponent(id="A#0", name="A", leader="OP13-004", weight=0.5)
    opp_b = MetaOpponent(id="B#0", name="B", leader="OP18-021", weight=0.5)

    def _entry(slot: int, opp: MetaOpponent, winner: str):
        return (
            {"slot_id": slot, "opp": opp, "cand_seat": "p1", "seed": f"s-{slot}"},
            {"winner": winner, "turn": 5, "trace": {"actions": [], "rules": {}}},
        )

    wins = [_entry(i, opp_a if i % 2 == 0 else opp_b, "p1") for i in range(10)]
    losses = [_entry(100 + i, opp_a, "p2") for i in range(2)]

    bal = _select_balanced_traces(deck, wins, losses, limit=4)
    assert len(bal) == 4
    assert sum(t.won for t in bal) == 2
    assert sum(not t.won for t in bal) == 2

    bal2 = _select_balanced_traces(deck, wins, losses[:1], limit=2)
    assert [t.won for t in bal2] == [True, False]

    backfill = _select_balanced_traces(deck, wins, [], limit=4)
    assert len(backfill) == 4
    assert all(t.won for t in backfill)

    scarce = _select_balanced_traces(deck, wins[:2], losses[:1], limit=4)
    assert len(scarce) == 3
    assert sum(t.won for t in scarce) == 2
    assert sum(not t.won for t in scarce) == 1

    assert _select_balanced_traces(deck, wins, losses, limit=0) == []


def test_specialist_cache_lru_cap_and_offload():
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    with _make_env() as env:
        ev = PairedEvaluator(
            env,
            cat,
            PACK_PATH,
            ADAPTERS_DIR,
            _sample_opps(4),
            device=torch.device("cpu"),
            batch_size=8,
            max_gpu_specialists=2,
        )
        m1, _ = ev.get_specialist("OP13-004")
        m2, _ = ev.get_specialist("OP18-021")
        assert list(ev._specialist_cache.keys()) == ["OP13-004", "OP18-021"]

        # Touch m1 to refresh LRU; loading m3 must evict m2 (not m1) to CPU cache
        assert ev.get_specialist("OP13-004")[0] is m1
        ev.get_specialist("OP18-079")
        assert list(ev._specialist_cache.keys()) == ["OP13-004", "OP18-079"]
        assert "OP18-021" in ev._specialist_cpu_cache
        assert ev._specialist_cpu_cache["OP18-021"][0] is m2

        # Unknown adapter returns base_model without consuming a specialist cache slot
        m_unk, _ = ev.get_specialist("NO-SUCH-LEADER")
        assert m_unk is ev.base_model
        assert len(ev._specialist_cache) == 2

        # Offload moves everything to CPU cache; clear removes both
        ev.offload_specialists_to_cpu()
        assert len(ev._specialist_cache) == 0
        assert len(ev._specialist_cpu_cache) == 3
        ev.clear_specialist_cache()
        assert len(ev._specialist_cache) == 0
        assert len(ev._specialist_cpu_cache) == 0


def test_evaluator_empty_seeds_duplicate_decks_and_truncated_games():
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None

    with _make_env(workers=2) as env:
        ev = PairedEvaluator(
            env,
            cat,
            PACK_PATH,
            ADAPTERS_DIR,
            _sample_opps(2),
            device=torch.device("cpu"),
            batch_size=8,
            max_gpu_specialists=1,
        )
        # Empty seeds
        empty_res = ev.evaluate_many([deck, deck], total_seeds=0, seed_prefix="empty")
        assert len(empty_res) == 2
        assert all(r.total_games == 0 and r.weighted_wr == 0.0 for r in empty_res)

        # Duplicate decks with pinned candidate + max_gpu_specialists=1 + traces
        dup_res = ev.evaluate_many(
            [deck, deck],
            total_seeds=2,
            seed_prefix="dup",
            record_traces_count=2,
            track_cards=True,
        )
        assert len(dup_res) == 2
        assert dup_res[0].total_games == 4
        assert dup_res[1].total_games == 4
        assert dup_res[0].per_game_outcomes == dup_res[1].per_game_outcomes
        assert dup_res[0].weighted_wr == dup_res[1].weighted_wr
        assert len(dup_res[0].traces) == 2
        assert len(dup_res[1].traces) == 2

        # Truncated games return clean stats and no traces
        with patch.object(
            env,
            "reset",
            side_effect=lambda specs: [
                {"id": s["id"], "done": True, "truncated": True, "winner": None, "turn": 50, "trace": {"actions": [], "rules": {}}}
                for s in specs
            ],
        ):
            trunc_res = ev.evaluate(
                deck, total_seeds=2, seed_prefix="trunc", record_traces_count=2, track_cards=True
            )
        assert trunc_res.total_games == 0
        assert trunc_res.total_truncated == 4
        assert trunc_res.weighted_wr == 0.0
        assert trunc_res.traces == []
        assert all(cs.total_games == 0 for cs in trunc_res.card_stats.values())


# ---------------------------------------------------------------------------
# ppo_lora.py
# ---------------------------------------------------------------------------


def test_ppo_fresh_lora_init_none_step_and_rust_roundtrip(tmp_path: Path):
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None

    with _make_env() as env:
        env_rows = env.assets()["cardRows"]
        base_model, base_meta = load_compact_pack(PACK_PATH, None, device="cpu", env_card_rows=env_rows)
        model, meta = build_trainable_pilot(
            PACK_PATH, None, env_rows, device=torch.device("cpu"), rank=8, alpha=16.0
        )
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        assert len(trainable_names) > 0
        assert all(n.endswith(("lora_a", "lora_b")) for n in trainable_names)
        base_w_before = model.blocks[0].qkv.weight.detach().clone()
        lora_b_before = model.blocks[0].qkv.lora_b.detach().clone()
        assert torch.all(lora_b_before == 0)

        obs = env.reset(
            [
                {
                    "id": 1,
                    "p1": "cand",
                    "p1Deck": deck.to_deck_asset(seed_key="OP18-060"),
                    "p2": "OP13-004#0",
                    "seed": "fresh-lora-seed-1",
                    "startingPlayer": "p1",
                }
            ]
        )[0]
        # Fresh LoRA with lora_b == 0 must match base model exactly
        p_base, _ = score_decisions_batch(base_model, base_meta, [obs], device=torch.device("cpu"), use_amp=False)
        p_fresh, _ = score_decisions_batch(model, meta, [obs], device=torch.device("cpu"), use_amp=False)
        assert np.allclose(p_base[0], p_fresh[0], atol=1e-6)

        samples: list[PPOTrajectorySample] = []
        for step in range(5):
            if obs["done"]:
                break
            probs_list, vals = score_decisions_batch(model, meta, [obs], device=torch.device("cpu"), use_amp=False)
            p = probs_list[0]
            act = int(np.argmax(p))
            samples.append(
                PPOTrajectorySample(
                    decision={
                        "compact": {
                            "global": obs["compact"]["global"].copy(),
                            "cards": obs["compact"]["cards"].copy(),
                            "options": obs["compact"]["options"].copy(),
                        }
                    },
                    action=act,
                    old_log_prob=float(math.log(max(float(p[act]), 1e-12))),
                    value=float(vals[0]),
                    advantage=1.0 if step % 2 == 0 else -1.0,
                    ret=1.0 if step % 2 == 0 else -1.0,
                )
            )
            obs = env.step_fast({1: act})[0]

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
        cfg = PPOLoRAConfig(minibatch=len(samples), microbatch=len(samples), target_kl=0.0)
        metrics = ppo_update_epoch(
            model, meta, opt, samples, cfg, device=torch.device("cpu"), rng=np.random.default_rng(0), use_amp=False
        )
        assert math.isfinite(metrics["policy_loss"])
        assert torch.equal(model.blocks[0].qkv.weight.detach(), base_w_before)
        assert not torch.equal(model.blocks[0].qkv.lora_b.detach(), lora_b_before)

        out_adapter = tmp_path / "fresh-lora-adapter.json"
        export_lora_adapter(model, meta, deck.short_id(), deck.leader, deck.cards, out_adapter)
        rust_id = env.load_scorer(PACK_PATH, out_adapter)
        assert rust_id > 0

        # Full greedy parity round-trip between exported fresh LoRA in Rust and reloaded PyTorch
        reloaded, r_meta = load_compact_pack(PACK_PATH, out_adapter, device="cpu", env_card_rows=env_rows)
        rust_res = env.reset(
            [
                {
                    "id": 10,
                    "p1": "cand",
                    "p1Deck": deck.to_deck_asset(seed_key="OP18-060"),
                    "p2": "OP13-004#0",
                    "seed": "fresh-lora-rt-1",
                    "startingPlayer": "p1",
                    "record": True,
                    "frozen": {"p1": rust_id, "p2": rust_id},
                }
            ]
        )[0]
        cur = env.reset(
            [
                {
                    "id": 20,
                    "p1": "cand",
                    "p1Deck": deck.to_deck_asset(seed_key="OP18-060"),
                    "p2": "OP13-004#0",
                    "seed": "fresh-lora-rt-1",
                    "startingPlayer": "p1",
                    "record": True,
                }
            ]
        )[0]
        while not cur["done"]:
            pl, _ = score_decisions_batch(reloaded, r_meta, [cur], device=torch.device("cpu"), use_amp=False)
            cur = env.step_fast({20: int(np.argmax(pl[0]))})[0]
        assert [a["actionId"] for a in cur["trace"]["actions"]] == [
            a["actionId"] for a in rust_res["trace"]["actions"]
        ]
        assert cur["winner"] == rust_res["winner"]


def test_ppo_adv_std_zero_and_empty_rollout_safety(tmp_path: Path):
    model = _tiny_model()
    add_lora_to_model(model, rank=4, alpha=8.0)
    _, meta = load_compact_pack(PACK_PATH, None, device="cpu")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    cfg = PPOLoRAConfig(minibatch=4, microbatch=2, target_kl=0.0, entropy_coef=0.0)

    # Empty rollout
    empty_m = ppo_update_epoch(
        model, meta, opt, [], cfg, device=torch.device("cpu"), rng=np.random.default_rng(0), use_amp=False
    )
    assert empty_m == {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}

    # Identical float32 advantages (0.3 is non-exact binary float -> previously amplified 1e-8 noise)
    dec = _make_synthetic_decision(n_opts=3, globs=model.globs, c_nums=model.card_nums, opts=model.opts)
    samples = [
        PPOTrajectorySample(decision=dec, action=0, old_log_prob=-1.0, value=0.1, advantage=0.3, ret=0.4)
        for _ in range(3)
    ]
    m = ppo_update_epoch(
        model, meta, opt, samples, cfg, device=torch.device("cpu"), rng=np.random.default_rng(0), use_amp=False
    )
    assert m["policy_loss"] == 0.0
    assert math.isfinite(m["value_loss"])

    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None
    with _make_env() as env:
        empty_adapters = tmp_path / "no-adapters"
        empty_adapters.mkdir()
        ev = PairedEvaluator(
            env, cat, PACK_PATH, empty_adapters, _sample_opps(1), device=torch.device("cpu"), batch_size=4
        )
        # Empty decks / opponents / target_decisions=0
        s_empty, st_empty = _collect_rollout(
            env, ev, model, meta, None, [], _sample_opps(1),
            target_decisions=4, games_per_batch=1, league_prob=0.0, gamma=1.0, lam=0.95,
            rng=np.random.default_rng(0), seed_prefix="e",
        )
        assert s_empty == [] and st_empty["decisions"] == 0.0

        # Always-truncated env must terminate cleanly via max_spawned_games cap
        with patch.object(
            env,
            "reset",
            side_effect=lambda specs: [{"id": s["id"], "done": True, "truncated": True, "winner": None} for s in specs],
        ):
            s_tr, st_tr = _collect_rollout(
                env, ev, model, meta, None, [deck], _sample_opps(1),
                target_decisions=2, games_per_batch=1, league_prob=0.0, gamma=1.0, lam=0.95,
                rng=np.random.default_rng(0), seed_prefix="tr",
            )
        assert s_tr == []
        assert st_tr["games_truncated"] == 4.0

        # End-to-end fresh train_ppo_lora_pilot with empty_decks error & full run without v74 adapter
        with pytest.raises(ValueError, match="non-empty"):
            train_ppo_lora_pilot(
                env=env,
                evaluator=ev,
                leader_id="OP18-060",
                candidate_decks=[],
                init_adapter_path=None,
                out_dir=tmp_path / "err",
                cfg=cfg,
            )

        out_dir = tmp_path / "fresh_ppo"
        tiny_cfg = PPOLoRAConfig(
            iterations=1,
            decisions_per_iter=8,
            games_per_batch=1,
            ppo_epochs=1,
            minibatch=4,
            microbatch=4,
            eval_seeds=1,
            rank=4,
            alpha=8.0,
            target_kl=0.0,
        )
        report = train_ppo_lora_pilot(
            env=env,
            evaluator=ev,
            leader_id="OP18-060",
            candidate_decks=[deck],
            init_adapter_path=None,
            out_dir=out_dir,
            cfg=tiny_cfg,
            seed_prefix="fresh-e2e",
        )
        assert Path(report["candidate_adapter_path"]).is_file()
        assert Path(report["candidate_pt_path"]).is_file()
        assert env.load_scorer(PACK_PATH, report["candidate_adapter_path"]) > 0
        assert len(ev._specialist_cache) == 0


# ---------------------------------------------------------------------------
# env.py
# ---------------------------------------------------------------------------


def test_env_empty_calls_close_idempotence_and_raw_json_scorer():
    with _make_env() as env:
        assert env.reset([]) == []
        assert env.step_fast({}) == []
        assert env.step_with_next({}) == []
        assert env.step_with_next({}, {1: {"id": 1}}) == []

        # Raw >PATH_MAX JSON string must not raise OSError(ENAMETOOLONG)
        raw_pack_str = PACK_PATH.read_text(encoding="utf-8")
        assert len(raw_pack_str) > 4096
        adapter_dict = json.loads(ADAPTER_OP18_060.read_text(encoding="utf-8"))
        scorer_id = env.load_scorer(raw_pack_str, adapter_dict)
        assert scorer_id > 0
        assert env.drop_scorer(scorer_id) is True

        # Null result handle guard
        with (
            patch.object(env._lib, "optcg_env_step_fast", return_value=0),
            pytest.raises(RuntimeError, match="null result handle"),
        ):
            env.step_fast({1: 0})

        env.close()
        env.close()
        env.close()
        with pytest.raises(RuntimeError, match="closed"):
            env.reset([{"id": 1}])
        with pytest.raises(RuntimeError, match="closed"):
            env.step_fast({1: 0})
        with pytest.raises(RuntimeError, match="closed"):
            env.step_with_next({1: 0}, {1: {"id": 1}})
        with pytest.raises(RuntimeError, match="closed"):
            env.load_scorer(PACK_PATH)
        with pytest.raises(RuntimeError, match="closed"):
            env.drop_scorer(1)


def test_env_decode_c_entry_and_sparse_card_rows():
    entry = _CResultEntry()
    entry.id = 7
    entry.seat = 99  # invalid seat byte must not raise IndexError
    entry.next_idx = 5  # out of bounds
    arr = (_CResultEntry * 1)(entry)
    with pytest.raises(RuntimeError, match="next_idx out of bounds"):
        _decode_c_entry(arr, 1, 0, b"", None)

    entry.next_idx = -1
    entry.flags = _FLAG_HAS_COMPACT
    entry.g_off = 0
    entry.g_len = 10
    arr = (_CResultEntry * 1)(entry)
    with pytest.raises(RuntimeError, match="compact tensor slice out of bounds"):
        _decode_c_entry(arr, 1, 0, b"", np.zeros((2,), dtype=np.float32))

    entry.flags = _FLAG_HAS_PRIV
    entry.p_off = 1
    entry.p_len = 5
    arr = (_CResultEntry * 1)(entry)
    with pytest.raises(RuntimeError, match="privileged slice out of bounds"):
        _decode_c_entry(arr, 1, 0, b"", np.zeros((2,), dtype=np.float32))

    entry.flags = 0
    arr = (_CResultEntry * 1)(entry)
    decoded = _decode_c_entry(arr, 1, 0, b"", None)
    assert "seat" not in decoded

    # Sparse, empty, and negative card_row_to_id
    with _make_env() as env:
        env._assets_cache = {"cardRows": {"A": 0, "B": 3}}
        assert env.card_row_to_id() == ["A", "", "", "B"]
        env._assets_cache = {"cardRows": {}}
        assert env.card_row_to_id() == []
        env._assets_cache = {"cardRows": {"BAD": -1}}
        with pytest.raises(ValueError, match="Negative card row"):
            env.card_row_to_id()


# ---------------------------------------------------------------------------
# scripts/setup_engine.py
# ---------------------------------------------------------------------------


def test_setup_engine_manifest_script_hashes_and_idempotence(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for p in setup_engine.required_artifacts(cache_dir):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("ok", encoding="utf-8")

    expected = {
        "pinnedSha": setup_engine.PINNED_SHA,
        "patchSha256": setup_engine.sha256_file(setup_engine.PATCH_PATH),
        "compactAssetsScriptSha256": setup_engine.sha256_file(setup_engine.COMPACT_ASSETS_SCRIPT),
        "catalogScriptSha256": setup_engine.sha256_file(setup_engine.CATALOG_SCRIPT),
        "modelRelease": setup_engine.MODEL_RELEASE_TAG,
    }
    full_manifest = {**expected, "libFile": setup_engine.lib_filename(), "modelAssets": ["scorer-model.json"]}
    (cache_dir / "manifest.json").write_text(json.dumps(full_manifest), encoding="utf-8")

    assert setup_engine.is_cache_valid(cache_dir, expected) is True
    # Idempotent cache hit returns full manifest without running build steps
    with patch.object(setup_engine, "ensure_open_optcg_repo", side_effect=AssertionError("should not rebuild")):
        ret1 = setup_engine.build_and_cache(cache_dir, tmp_path / "src", skip_build_if_cached=True)
        ret2 = setup_engine.build_and_cache(cache_dir, tmp_path / "src", skip_build_if_cached=True)
    assert ret1 == full_manifest
    assert ret2 == full_manifest

    # Stale/missing exporter script hashes invalidate cache
    for key in ("compactAssetsScriptSha256", "catalogScriptSha256", "patchSha256"):
        bad = dict(full_manifest)
        bad[key] = "deadbeef"
        (cache_dir / "manifest.json").write_text(json.dumps(bad), encoding="utf-8")
        assert setup_engine.is_cache_valid(cache_dir, expected) is False

        missing = dict(full_manifest)
        missing.pop(key)
        (cache_dir / "manifest.json").write_text(json.dumps(missing), encoding="utf-8")
        assert setup_engine.is_cache_valid(cache_dir, expected) is False

    # Non-dict manifest JSON invalidates cache safely
    (cache_dir / "manifest.json").write_text("[]", encoding="utf-8")
    assert setup_engine.is_cache_valid(cache_dir, expected) is False


def test_collate_decisions_no_mutation_and_play_payoff_masking():
    from optcg_opt.model import PLAY_CARD_TYPE, PLAY_PAYOFF_COLUMNS, POOLED_ZONES

    cards = np.zeros((4, 2 + 38), dtype=np.float32)
    cards[:, 0] = [0.0, 1.0, 2.0, 3.0]
    cards[:, 1] = [0.0, float(POOLED_ZONES[0]), 4.0, float(POOLED_ZONES[1])]
    opts = np.ones((2, OPTION_INDEX + 127), dtype=np.float32) * 3.0
    opts[0, 0] = float(PLAY_CARD_TYPE)
    opts[1, 0] = 0.0
    opts[:, OPTION_INDEX + OPTION_ROW_COLUMN] = 7.0
    opts_orig = opts.copy()

    dec = {
        "compact": {
            "global": np.ones((47,), dtype=np.float32),
            "cards": cards,
            "options": opts,
        }
    }

    batch_masked = collate_decisions(
        [dec],
        device=torch.device("cpu"),
        expected_globs=47,
        expected_card_nums=38,
        expected_opts=127,
        play_payoff=False,
    )
    # Caller's options array must NOT be mutated
    assert np.array_equal(opts, opts_orig)
    # Pooled zones excluded from sequence
    seq_vals = [int(v) for v in batch_masked["sequence"][0].tolist() if v >= 0]
    assert seq_vals == [0, 2]
    # OPTION_ROW_COLUMN extracted into option_idx[..., 5] and zeroed in option_num
    assert int(batch_masked["option_idx"][0, 0, 5]) == 7
    assert float(batch_masked["option_num"][0, 0, OPTION_ROW_COLUMN]) == 0.0
    # Payoff columns zeroed on PLAY_CARD_TYPE row only when play_payoff=False
    for c in PLAY_PAYOFF_COLUMNS:
        assert float(batch_masked["option_num"][0, 0, c]) == 0.0
        assert float(batch_masked["option_num"][0, 1, c]) == 3.0

    batch_unmasked = collate_decisions(
        [dec],
        device=torch.device("cpu"),
        expected_globs=47,
        expected_card_nums=38,
        expected_opts=127,
        play_payoff=True,
    )
    for c in PLAY_PAYOFF_COLUMNS:
        assert float(batch_unmasked["option_num"][0, 0, c]) == 3.0


def test_evaluator_default_cap_and_one_option_short_circuit_and_grouped_traces():
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None

    with _make_env(workers=2) as env:
        ev = PairedEvaluator(
            env,
            cat,
            PACK_PATH,
            ADAPTERS_DIR,
            _sample_opps(3),
            device=torch.device("cpu"),
            batch_size=16,
        )
        assert ev.max_gpu_specialists >= 12

        # Spy on score_decisions_batch inside evaluator module: no <=1-option decision should enter GPU
        import optcg_opt.evaluator as ev_mod

        seen_opt_counts: list[int] = []
        orig_score = ev_mod.score_decisions_batch

        def _spy_score(*args, **kwargs):
            decisions = args[2]
            for d in decisions:
                seen_opt_counts.append(len(d["compact"]["options"]))
            return orig_score(*args, **kwargs)

        with patch.object(ev_mod, "score_decisions_batch", side_effect=_spy_score):
            res = ev.evaluate(
                deck,
                total_seeds=3,
                seed_prefix="sc-trace",
                record_traces_count=2,
                track_cards=True,
            )
        assert res.total_games == 6
        assert len(seen_opt_counts) > 0
        assert all(c > 1 for c in seen_opt_counts)
        assert len(res.traces) == 2

