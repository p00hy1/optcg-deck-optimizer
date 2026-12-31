"""Tests for GAE math, LoRA freeze/trainability, 1-step PPO update, and Rust adapter round-trip."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from optcg_opt.config import PPOLoRAConfig
from optcg_opt.env import NativeRustEnv
from optcg_opt.legality import CardCatalog
from optcg_opt.model import export_lora_adapter, score_decisions_batch
from optcg_opt.ppo_lora import (
    PPOTrajectorySample,
    build_trainable_pilot,
    compute_gae,
    ppo_update_epoch,
)

ARTIFACTS = Path(__file__).resolve().parents[1] / ".cache" / "artifacts"
PACK_PATH = ARTIFACTS / "models" / "model-v74-ppo" / "scorer-model.json"
ADAPTER_PATH = ARTIFACTS / "models" / "model-v74-ppo" / "scorer-adapter-op18-060.json"


def test_compute_gae_matches_hand_calculation():
    values = [0.2, 0.5]
    rewards = [0.0, 1.0]
    adv, rets = compute_gae(values, rewards, gamma=1.0, lam=0.95)
    # i=1: delta=1.0 + 0 - 0.5 = 0.5; adv[1]=0.5; ret[1]=1.0
    # i=0: delta=0.0 + 0.5 - 0.2 = 0.3; adv[0]=0.3 + 0.95*0.5 = 0.775; ret[0]=0.975
    assert math.isclose(float(adv[1]), 0.5, rel_tol=1e-6)
    assert math.isclose(float(adv[0]), 0.775, rel_tol=1e-6)
    assert math.isclose(float(rets[1]), 1.0, rel_tol=1e-6)
    assert math.isclose(float(rets[0]), 0.975, rel_tol=1e-6)


def test_ppo_lora_step_updates_only_lora_and_exports_valid_rust_adapter(tmp_path: Path):
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None

    with NativeRustEnv(
        ARTIFACTS / "libopen_optcg_native.so",
        ARTIFACTS / "mechanics-bundle.json",
        ARTIFACTS / "compact-assets.json",
        workers=1,
    ) as env:
        env_rows = env.assets()["cardRows"]
        model, meta = build_trainable_pilot(
            PACK_PATH, ADAPTER_PATH, env_rows, device=torch.device("cpu"), rank=16, alpha=32.0
        )
        # Base weights must be frozen; only lora_a / lora_b trainable
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        assert len(trainable_names) > 0
        assert all(n.endswith(("lora_a", "lora_b")) for n in trainable_names)
        base_weight_before = model.blocks[0].qkv.weight.detach().clone()
        lora_b_before = model.blocks[0].qkv.lora_b.detach().clone()

        # Gather a handful of real decisions from one game
        obs = env.reset(
            [
                {
                    "id": 1,
                    "p1": "cand",
                    "p1Deck": deck.to_deck_asset(seed_key="OP18-060"),
                    "p2": "OP13-004#0",
                    "seed": "ppo-unit-seed-1",
                    "startingPlayer": "p1",
                }
            ]
        )[0]
        samples: list[PPOTrajectorySample] = []
        for step in range(6):
            if obs["done"]:
                break
            probs_list, vals = score_decisions_batch(
                model, meta, [obs], device=torch.device("cpu"), chunk_size=1, use_amp=False
            )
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
        assert len(samples) >= 3

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
        cfg = PPOLoRAConfig(minibatch=len(samples), microbatch=len(samples), target_kl=0.0)
        metrics = ppo_update_epoch(
            model,
            meta,
            opt,
            samples,
            cfg,
            device=torch.device("cpu"),
            rng=np.random.default_rng(0),
            use_amp=False,
        )
        assert math.isfinite(metrics["policy_loss"])
        assert math.isfinite(metrics["value_loss"])
        assert math.isfinite(metrics["entropy"])
        assert torch.equal(model.blocks[0].qkv.weight.detach(), base_weight_before)
        assert not torch.equal(model.blocks[0].qkv.lora_b.detach(), lora_b_before)

        out_adapter = tmp_path / "ppo-updated-adapter.json"
        export_lora_adapter(model, meta, deck.short_id(), deck.leader, deck.cards, out_adapter)
        rust_id = env.load_scorer(PACK_PATH, out_adapter)
        assert rust_id > 0


def test_ppo_league_mirror_only_and_rollout_progress(tmp_path: Path):
    from unittest.mock import patch

    import optcg_opt.ppo_lora as ppo_mod
    from optcg_opt.config import MetaOpponent
    from optcg_opt.evaluator import PairedEvaluator

    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None

    with NativeRustEnv(
        ARTIFACTS / "libopen_optcg_native.so",
        ARTIFACTS / "mechanics-bundle.json",
        ARTIFACTS / "compact-assets.json",
        workers=1,
    ) as env:
        env_rows = env.assets()["cardRows"]
        policy_m, policy_meta = build_trainable_pilot(
            PACK_PATH, ADAPTER_PATH, env_rows, device=torch.device("cpu"), rank=4, alpha=8.0
        )
        league_m, league_meta = build_trainable_pilot(
            PACK_PATH, ADAPTER_PATH, env_rows, device=torch.device("cpu"), rank=4, alpha=8.0
        )
        non_mirror_opp = MetaOpponent(id="OP13-004#0", name="Sabo", leader="OP13-004", weight=1.0)
        mirror_opp = MetaOpponent(
            id="MIRROR:OP18-060",
            name="Mirror",
            leader="OP18-060",
            weight=1.0,
            cards=dict(deck.cards),
            is_mirror=True,
        )
        adapters_dir = ARTIFACTS / "models" / "model-v74-ppo"
        ev = PairedEvaluator(
            env, cat, PACK_PATH, adapters_dir, [non_mirror_opp], device=torch.device("cpu"), batch_size=4
        )
        orig_score = ppo_mod.score_decisions_batch

        # 1) Non-mirror opponent must NEVER be routed to league_snapshot even with league_prob=1.0
        called_models_nm: list[int] = []

        def _spy_nm(m, *args, **kwargs):
            called_models_nm.append(id(m))
            return orig_score(m, *args, **kwargs)

        progress_nm: list[tuple[int, int, int]] = []
        with patch.object(ppo_mod, "score_decisions_batch", side_effect=_spy_nm):
            _, stats_nm = ppo_mod._collect_rollout(
                env,
                ev,
                policy_m,
                policy_meta,
                (league_m, league_meta),
                [deck],
                [non_mirror_opp],
                target_decisions=1,
                games_per_batch=1,
                league_prob=1.0,
                gamma=1.0,
                lam=0.95,
                rng=np.random.default_rng(7),
                seed_prefix="nm-check",
                on_progress=lambda dg, dd, td: progress_nm.append((dg, dd, td)),
            )
        assert id(league_m) not in called_models_nm
        assert len(progress_nm) >= 1
        assert sum(x[0] for x in progress_nm) == int(
            stats_nm["games_finished"] + stats_nm["games_truncated"]
        )

        # 2) Mirror opponent with league_prob=1.0 MUST use league_snapshot
        called_models_m: list[int] = []

        def _spy_m(m, *args, **kwargs):
            called_models_m.append(id(m))
            return orig_score(m, *args, **kwargs)

        with patch.object(ppo_mod, "score_decisions_batch", side_effect=_spy_m):
            ppo_mod._collect_rollout(
                env,
                ev,
                policy_m,
                policy_meta,
                (league_m, league_meta),
                [deck],
                [mirror_opp],
                target_decisions=1,
                games_per_batch=1,
                league_prob=1.0,
                gamma=1.0,
                lam=0.95,
                rng=np.random.default_rng(7),
                seed_prefix="m-check",
            )
        assert id(league_m) in called_models_m

