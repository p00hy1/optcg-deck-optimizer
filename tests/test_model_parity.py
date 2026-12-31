"""Exact PyTorch vs Rust parity tests for CompactScorer (base, adapter, and exported LoRA)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from optcg_opt.env import NativeRustEnv
from optcg_opt.legality import CardCatalog
from optcg_opt.model import (
    export_lora_adapter,
    load_compact_pack,
    score_decisions_batch,
)

ARTIFACTS = Path(__file__).resolve().parents[1] / ".cache" / "artifacts"
PACK_PATH = ARTIFACTS / "models" / "model-v74-ppo" / "scorer-model.json"
ADAPTER_PATH = ARTIFACTS / "models" / "model-v74-ppo" / "scorer-adapter-op18-060.json"


def _make_env() -> NativeRustEnv:
    return NativeRustEnv(
        lib_path=ARTIFACTS / "libopen_optcg_native.so",
        bundle_path=ARTIFACTS / "mechanics-bundle.json",
        assets_path=ARTIFACTS / "compact-assets.json",
        workers=1,
    )


def _run_rust_game(env: NativeRustEnv, p1_asset: dict, p2_id: str, seed: str, scorer_id: int) -> dict:
    spec = {
        "id": 100,
        "p1": "cand",
        "p1Deck": p1_asset,
        "p2": p2_id,
        "seed": seed,
        "startingPlayer": "p1",
        "record": True,
        "frozen": {"p1": scorer_id, "p2": scorer_id},
    }
    res = env.reset([spec])[0]
    assert "error" not in res, res.get("error")
    assert res["done"] is True
    return res


def _run_pytorch_game(
    env: NativeRustEnv,
    p1_asset: dict,
    p2_id: str,
    seed: str,
    model,
    meta,
    device,
) -> tuple[dict, int]:
    spec = {
        "id": 200,
        "p1": "cand",
        "p1Deck": p1_asset,
        "p2": p2_id,
        "seed": seed,
        "startingPlayer": "p1",
        "record": True,
    }
    cur = env.reset([spec])[0]
    decisions = 0
    while not cur["done"]:
        probs_list, _ = score_decisions_batch(
            model, meta, [cur], device=device, chunk_size=1, use_amp=False
        )
        action_idx = int(np.argmax(probs_list[0]))
        cur = env.step_fast({200: action_idx})[0]
        decisions += 1
    assert "error" not in cur, cur.get("error")
    return cur, decisions


@pytest.mark.parametrize(
    "adapter_path,keep_lora",
    [
        (None, False),
        (ADAPTER_PATH, False),
        (ADAPTER_PATH, True),
    ],
)
def test_pytorch_matches_rust_greedy_game_100_percent(adapter_path: Path | None, keep_lora: bool):
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None
    p1_asset = deck.to_deck_asset(seed_key="OP18-060")

    with _make_env() as env:
        env_card_rows = env.assets()["cardRows"]
        rust_id = env.load_scorer(PACK_PATH, adapter_path)
        model, meta = load_compact_pack(
            PACK_PATH,
            adapter_path,
            device="cpu",
            keep_lora_trainable=keep_lora,
            env_card_rows=env_card_rows,
        )
        for seed in ("parity-seed-1", "parity-seed-2"):
            rust_res = _run_rust_game(env, p1_asset, "OP13-004#0", seed, rust_id)
            pt_res, n_dec = _run_pytorch_game(
                env, p1_asset, "OP13-004#0", seed, model, meta, model.card.weight.device
            )
            rust_actions = [a["actionId"] for a in rust_res["trace"]["actions"]]
            pt_actions = [a["actionId"] for a in pt_res["trace"]["actions"]]
            assert n_dec > 10
            assert pt_actions == rust_actions, (
                f"Action divergence on seed={seed}, adapter={adapter_path}, keep_lora={keep_lora}: "
                f"len(pt)={len(pt_actions)} vs len(rust)={len(rust_actions)}"
            )
            assert pt_res["turn"] == rust_res["turn"]
            assert pt_res["winner"] == rust_res["winner"]


def test_export_lora_adapter_roundtrip_into_rust(tmp_path: Path):
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    deck = cat.default_community_deck("OP18-060")
    assert deck is not None
    p1_asset = deck.to_deck_asset(seed_key="OP18-060")

    with _make_env() as env:
        env_card_rows = env.assets()["cardRows"]
        model, meta = load_compact_pack(
            PACK_PATH,
            ADAPTER_PATH,
            device="cpu",
            keep_lora_trainable=True,
            env_card_rows=env_card_rows,
        )
        out_adapter = tmp_path / "exported-adapter.json"
        export_lora_adapter(model, meta, deck.short_id(), deck.leader, deck.cards, out_adapter)

        rust_id = env.load_scorer(PACK_PATH, out_adapter)
        reloaded, r_meta = load_compact_pack(
            PACK_PATH, out_adapter, device="cpu", env_card_rows=env_card_rows
        )
        rust_res = _run_rust_game(env, p1_asset, "OP13-004#0", "roundtrip-seed-1", rust_id)
        pt_res, n_dec = _run_pytorch_game(
            env, p1_asset, "OP13-004#0", "roundtrip-seed-1", reloaded, r_meta, reloaded.card.weight.device
        )
        assert n_dec > 10
        assert [a["actionId"] for a in pt_res["trace"]["actions"]] == [
            a["actionId"] for a in rust_res["trace"]["actions"]
        ]
        assert pt_res["winner"] == rust_res["winner"]
