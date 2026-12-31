"""Stage-2 PyTorch CUDA PPO + LoRA fine-tuner for target Leader piloting."""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .analysis import paired_difference
from .config import MetaOpponent, PPOLoRAConfig
from .env import NativeRustEnv
from .evaluator import PairedEvaluator
from .legality import CardCatalog, Deck
from .model import (
    CompactScorerPyTorch,
    LoadedPackMeta,
    add_lora_to_model,
    autocast_bfloat16_enabled,
    collate_decisions,
    export_lora_adapter,
    load_compact_pack,
    score_decisions_batch,
)


def compute_gae(
    values: list[float],
    rewards: list[float],
    *,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-trajectory Generalized Advantage Estimation (GAE).

    Matches `open-optcg/ml/sys1/compact_ppo.py:gae` with terminal value = 0.
    """
    n = len(values)
    adv = np.zeros((n,), dtype=np.float32)
    running = 0.0
    next_value = 0.0
    for i in range(n - 1, -1, -1):
        delta = rewards[i] + gamma * next_value - values[i]
        running = delta + gamma * lam * running
        adv[i] = running
        next_value = values[i]
    returns = adv + np.asarray(values, dtype=np.float32)
    return adv, returns


def lora_state_dict(model: CompactScorerPyTorch) -> dict[str, torch.Tensor]:
    """Extract only trainable LoRA parameters for lightweight Drive checkpointing."""
    return {
        name: p.detach().float().cpu().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def load_lora_state_dict_(model: CompactScorerPyTorch, state: dict[str, torch.Tensor]) -> None:
    named = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor in state.items():
            if name in named:
                named[name].copy_(tensor.to(device=named[name].device, dtype=named[name].dtype))


def build_trainable_pilot(
    base_pack_path: Path,
    init_adapter_path: Path | None,
    env_card_rows: dict[str, int],
    *,
    device: torch.device,
    rank: int = 16,
    alpha: float = 32.0,
) -> tuple[CompactScorerPyTorch, LoadedPackMeta]:
    """Create a LoRA-trainable PyTorch pilot initialized from existing adapter or fresh LoRA."""
    if init_adapter_path is not None and init_adapter_path.is_file():
        model, meta = load_compact_pack(
            base_pack_path,
            init_adapter_path,
            device=device,
            keep_lora_trainable=True,
            env_card_rows=env_card_rows,
        )
    else:
        model, meta = load_compact_pack(
            base_pack_path,
            None,
            device=device,
            keep_lora_trainable=False,
            env_card_rows=env_card_rows,
        )
        add_lora_to_model(model, rank=rank, alpha=alpha)
    return model, meta


def _sample_sharp_action(
    probs: np.ndarray,
    *,
    greedy_prob: float,
    temperature: float,
    rng: np.random.Generator,
) -> int:
    """Sample an action sharply (greedy with `greedy_prob`, else low-temperature softmax)."""
    n = len(probs)
    if n <= 1:
        return 0
    clean = np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if rng.random() < greedy_prob or temperature <= 1e-4:
        return int(np.argmax(clean))
    logits = np.log(np.clip(clean, 1e-12, 1.0)) / float(temperature)
    logits -= float(np.max(logits))
    exp_l = np.exp(logits)
    s = float(exp_l.sum())
    if not math.isfinite(s) or s <= 0.0:
        p = np.full((n,), 1.0 / n, dtype=np.float64)
    else:
        p = exp_l / s
    return int(rng.choice(n, p=p))


def compute_pfsp_weights(
    base_weights: np.ndarray,
    opp_ids: list[str],
    ema_wr: dict[str, float],
    *,
    pfsp_alpha: float = 0.5,
    pfsp_power: float = 2.0,
) -> np.ndarray:
    """Compute Prioritized Fictitious Self-Play opponent weights mixed with base meta weights."""
    n = len(opp_ids)
    base_arr = np.asarray(base_weights, dtype=np.float64)
    if len(base_arr) != n:
        raise ValueError(f"base_weights length ({len(base_arr)}) != opp_ids length ({n})")
    if n == 0:
        return np.empty((0,), dtype=np.float64)

    base_clean = np.where(np.isfinite(base_arr) & (base_arr > 0.0), base_arr, 0.0)
    b_sum = float(base_clean.sum())
    if not math.isfinite(b_sum) or b_sum <= 0.0:
        base_norm = np.full((n,), 1.0 / n, dtype=np.float64)
    else:
        base_norm = base_clean / b_sum

    pfsp_raw = np.empty((n,), dtype=np.float64)
    power = float(pfsp_power)
    for i, oid in enumerate(opp_ids):
        raw_wr = float(ema_wr.get(oid, 0.5))
        if not math.isfinite(raw_wr):
            raw_wr = 0.5
        wr = max(0.0, min(1.0, raw_wr))
        pfsp_raw[i] = base_norm[i] * ((1.05 - wr) ** power)

    p_sum = float(pfsp_raw.sum())
    if not math.isfinite(p_sum) or p_sum <= 0.0:
        pfsp_norm = base_norm
    else:
        pfsp_norm = pfsp_raw / p_sum

    alpha = max(0.0, min(1.0, float(pfsp_alpha)))
    mixed = (1.0 - alpha) * base_norm + alpha * pfsp_norm
    m_sum = float(mixed.sum())
    if not math.isfinite(m_sum) or m_sum <= 0.0:
        return np.full((n,), 1.0 / n, dtype=np.float64)
    return mixed / m_sum


@dataclass
class PPOTrajectorySample:
    decision: dict[str, Any]
    action: int
    old_log_prob: float
    value: float
    advantage: float
    ret: float


def _collect_rollout(
    env: NativeRustEnv,
    evaluator: PairedEvaluator,
    policy_model: CompactScorerPyTorch,
    policy_meta: LoadedPackMeta,
    league_snapshot: tuple[CompactScorerPyTorch, LoadedPackMeta] | None,
    decks: list[Deck],
    opponents: list[MetaOpponent],
    *,
    target_decisions: int,
    games_per_batch: int,
    league_prob: float,
    gamma: float,
    lam: float,
    rng: np.random.Generator,
    seed_prefix: str,
    opp_weight_overrides: np.ndarray | None = None,
    opponent_greedy_prob: float = 0.7,
    opponent_temperature: float = 0.4,
    fixed_opponent_model: tuple[CompactScorerPyTorch, LoadedPackMeta] | None = None,
    on_progress: Callable[[int, int, int], None] | None = None,
) -> tuple[list[PPOTrajectorySample], dict[str, Any]]:
    if not decks or not opponents or target_decisions <= 0:
        return [], {
            "decisions": 0.0,
            "games_finished": 0.0,
            "games_truncated": 0.0,
            "rollout_wr": 0.0,
            "per_opp_wr": {},
        }

    if opp_weight_overrides is not None and len(opp_weight_overrides) == len(opponents):
        raw_weights = np.asarray(opp_weight_overrides, dtype=np.float64)
        raw_weights = np.where(np.isfinite(raw_weights) & (raw_weights > 0.0), raw_weights, 0.0)
    else:
        raw_weights = np.array(
            [
                float(o.weight) if (math.isfinite(float(o.weight)) and float(o.weight) > 0.0) else 0.0
                for o in opponents
            ],
            dtype=np.float64,
        )
    w_sum = float(raw_weights.sum())
    opp_weights = (
        raw_weights / w_sum
        if (math.isfinite(w_sum) and w_sum > 0.0)
        else np.full(len(opponents), 1.0 / len(opponents), dtype=np.float64)
    )

    next_slot_id = 1
    batch_slots = max(1, int(games_per_batch))
    max_spawned_games = max(batch_slots * 4, int(target_decisions))
    active_jobs: dict[int, dict[str, Any]] = {}
    trajectories: dict[int, list[dict[str, Any]]] = {}
    samples: list[PPOTrajectorySample] = []
    wins = 0
    losses = 0
    truncated = 0
    per_opp_wins: dict[str, int] = {}
    per_opp_losses: dict[str, int] = {}

    def _safe_sample_action(probs: np.ndarray) -> tuple[int, float]:
        p = probs.astype(np.float64)
        p_sum = float(p.sum())
        if not np.isfinite(p_sum) or p_sum <= 0.0:
            p = np.full((len(p),), 1.0 / max(1, len(p)), dtype=np.float64)
        else:
            p = p / p_sum
        act = int(rng.choice(len(p), p=p))
        return act, float(math.log(max(p[act], 1e-12)))

    def _new_spec() -> dict[str, Any]:
        nonlocal next_slot_id
        sid = next_slot_id
        next_slot_id += 1
        deck = decks[int(rng.integers(0, len(decks)))]
        cand_seat = "p1" if rng.random() < 0.5 else "p2"
        opp = opponents[int(rng.choice(len(opponents), p=opp_weights))]
        is_mirror_opp = bool(opp.is_mirror) or (opp.leader.upper() == deck.leader.upper())
        use_league = is_mirror_opp and league_snapshot is not None and rng.random() < league_prob
        seed = f"{seed_prefix}-{sid}"

        cand_asset = deck.to_deck_asset(seed_key=deck.leader)
        spec: dict[str, Any] = {
            "id": sid,
            "seed": seed,
            "startingPlayer": "p1",
        }
        if opp.variant_decks:
            v_idx = sid % len(opp.variant_decks)
            opp_cards = opp.variant_decks[v_idx]
            opp_seed_key = f"opp-{opp.id}-v{v_idx}"
        else:
            opp_cards = opp.cards
            opp_seed_key = f"opp-{opp.id}"
        opp_deck_asset = (
            Deck(leader=opp.leader, cards=opp_cards).to_deck_asset(seed_key=opp_seed_key)
            if opp_cards
            else None
        )
        if cand_seat == "p1":
            spec["p1"] = deck.short_id()
            spec["p1Deck"] = cand_asset
            spec["p2"] = opp.id
            if opp_deck_asset is not None:
                spec["p2Deck"] = opp_deck_asset
        else:
            spec["p1"] = opp.id
            if opp_deck_asset is not None:
                spec["p1Deck"] = opp_deck_asset
            spec["p2"] = deck.short_id()
            spec["p2Deck"] = cand_asset

        active_jobs[sid] = {
            "slot_id": sid,
            "cand_seat": cand_seat,
            "opp_id": opp.id,
            "opp_leader": opp.leader.upper(),
            "use_league": use_league,
        }
        trajectories[sid] = []
        return spec

    def _finish_slot(sid: int, res: dict[str, Any]) -> None:
        nonlocal wins, losses, truncated
        job = active_jobs.pop(sid)
        traj = trajectories.pop(sid, [])
        if res.get("truncated") or res.get("winner") not in ("p1", "p2"):
            truncated += 1
            return
        won = res["winner"] == job["cand_seat"]
        opp_id = job["opp_id"]
        if won:
            wins += 1
            per_opp_wins[opp_id] = per_opp_wins.get(opp_id, 0) + 1
        else:
            losses += 1
            per_opp_losses[opp_id] = per_opp_losses.get(opp_id, 0) + 1
        if not traj:
            return
        rewards = [0.0] * len(traj)
        rewards[-1] = 1.0 if won else -1.0
        vals = [t["value"] for t in traj]
        advs, rets = compute_gae(vals, rewards, gamma=gamma, lam=lam)
        for t, adv, ret in zip(traj, advs, rets):
            samples.append(
                PPOTrajectorySample(
                    decision=t["decision"],
                    action=t["action"],
                    old_log_prob=t["log_prob"],
                    value=t["value"],
                    advantage=float(adv),
                    ret=float(ret),
                )
            )

    active_obs: dict[int, dict[str, Any]] = {}
    unflushed_games = 0
    last_prog_t = time.monotonic()

    def _fill_slots(limit_new: int | None = None) -> None:
        nonlocal unflushed_games
        remaining = max_spawned_games - (next_slot_id - 1)
        if remaining <= 0 or len(samples) >= target_decisions:
            return
        want = batch_slots - len(active_jobs)
        if limit_new is not None:
            want = min(want, limit_new)
        want = min(want, remaining)
        while want > 0 and len(samples) < target_decisions:
            specs = [_new_spec() for _ in range(want)]
            for res in env.reset(specs):
                if "error" in res:
                    raise RuntimeError(f"PPO rollout reset error: {res['error']}")
                if res["done"]:
                    _finish_slot(res["id"], res)
                    unflushed_games += 1
                else:
                    active_obs[res["id"]] = res
            remaining = max_spawned_games - (next_slot_id - 1)
            want = min(batch_slots - len(active_jobs), remaining)

    _fill_slots()

    while len(samples) < target_decisions and active_obs:
        learner_items: list[tuple[int, dict[str, Any]]] = []
        league_items: list[tuple[int, dict[str, Any]]] = []
        opp_groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        chosen: dict[int, int] = {}

        for sid, obs in active_obs.items():
            job = active_jobs[sid]
            if obs["seat"] == job["cand_seat"]:
                learner_items.append((sid, obs))
            elif len(obs["compact"]["options"]) <= 1:
                chosen[sid] = 0
            elif job["use_league"] and league_snapshot is not None:
                league_items.append((sid, obs))
            else:
                opp_groups.setdefault(job["opp_leader"], []).append((sid, obs))

        if learner_items:
            probs_list, vals = score_decisions_batch(
                policy_model,
                policy_meta,
                [o for _, o in learner_items],
                device=evaluator.device,
                chunk_size=evaluator.batch_size,
                use_amp=evaluator.use_amp,
            )
            for (sid, obs), probs, val in zip(learner_items, probs_list, vals):
                act, lp = _safe_sample_action(probs)
                chosen[sid] = act
                # Deep-copy compact numpy arrays so buffer reuse never mutates samples
                comp = obs["compact"]
                trajectories[sid].append(
                    {
                        "decision": {
                            "compact": {
                                "global": comp["global"].copy(),
                                "cards": comp["cards"].copy(),
                                "options": comp["options"].copy(),
                            }
                        },
                        "action": act,
                        "log_prob": lp,
                        "value": float(val),
                    }
                )

        if league_items and league_snapshot is not None:
            lm, lmeta = league_snapshot
            probs_list, _ = score_decisions_batch(
                lm,
                lmeta,
                [o for _, o in league_items],
                device=evaluator.device,
                chunk_size=evaluator.batch_size,
                use_amp=evaluator.use_amp,
            )
            for (sid, _), probs in zip(league_items, probs_list):
                chosen[sid] = _sample_sharp_action(
                    probs,
                    greedy_prob=opponent_greedy_prob,
                    temperature=opponent_temperature,
                    rng=rng,
                )

        ordered_opp_keys = sorted(
            opp_groups.keys(), key=lambda k: 0 if k in evaluator._specialist_cache else 1
        )
        for opp_key in ordered_opp_keys:
            items = opp_groups[opp_key]
            if fixed_opponent_model is not None:
                om, ometa = fixed_opponent_model
            else:
                om, ometa = evaluator.get_specialist(opp_key)
            probs_list, _ = score_decisions_batch(
                om,
                ometa,
                [o for _, o in items],
                device=evaluator.device,
                chunk_size=evaluator.batch_size,
                use_amp=evaluator.use_amp,
            )
            for (sid, _), probs in zip(items, probs_list):
                chosen[sid] = _sample_sharp_action(
                    probs,
                    greedy_prob=opponent_greedy_prob,
                    temperature=opponent_temperature,
                    rng=rng,
                )

        active_obs.clear()
        step_results = env.step_fast(chosen)
        finished_count = 0
        for res in step_results:
            if "error" in res:
                raise RuntimeError(f"PPO rollout step error: {res['error']}")
            if res["done"]:
                _finish_slot(res["id"], res)
                finished_count += 1
            else:
                active_obs[res["id"]] = res
        if finished_count > 0:
            unflushed_games += finished_count
            if len(samples) < target_decisions:
                _fill_slots()

        if on_progress is not None:
            now_m = time.monotonic()
            if (now_m - last_prog_t) >= 1.5:
                delta_g = unflushed_games
                unflushed_games = 0
                last_prog_t = now_m
                on_progress(delta_g, len(samples), target_decisions)

    if on_progress is not None and (unflushed_games > 0 or len(samples) > 0):
        delta_g = unflushed_games
        unflushed_games = 0
        on_progress(delta_g, len(samples), target_decisions)

    trajectories.clear()
    active_obs.clear()
    active_jobs.clear()

    total_finished = wins + losses
    per_opp_wr: dict[str, float] = {}
    for oid in set(per_opp_wins) | set(per_opp_losses):
        w = per_opp_wins.get(oid, 0)
        l_cnt = per_opp_losses.get(oid, 0)
        if w + l_cnt > 0:
            per_opp_wr[oid] = w / (w + l_cnt)
    stats: dict[str, Any] = {
        "decisions": float(len(samples)),
        "games_finished": float(total_finished),
        "games_truncated": float(truncated),
        "rollout_wr": (wins / total_finished) if total_finished > 0 else 0.0,
        "per_opp_wr": per_opp_wr,
    }
    return samples, stats


def ppo_update_epoch(
    model: CompactScorerPyTorch,
    meta: LoadedPackMeta,
    optimizer: torch.optim.Optimizer,
    samples: list[PPOTrajectorySample],
    cfg: PPOLoRAConfig,
    *,
    device: torch.device,
    rng: np.random.Generator,
    use_amp: bool,
) -> dict[str, float]:
    """Run one clipped PPO update epoch over collected on-policy samples."""
    if not samples:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}

    advs = np.asarray([s.advantage for s in samples], dtype=np.float32)
    adv_mean = float(advs.mean())
    adv_std = float(advs.std())
    if not math.isfinite(adv_std) or adv_std < 1e-8:
        norm_advs = np.zeros_like(advs, dtype=np.float32)
    else:
        norm_advs = (advs - adv_mean) / (adv_std + 1e-8)

    order = rng.permutation(len(samples))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    amp_enabled = autocast_bfloat16_enabled(device, use_amp)

    model.train()
    mb_size = max(1, min(cfg.minibatch, len(samples)))
    micro_size = max(1, min(cfg.microbatch, mb_size))

    tot_pol = 0.0
    tot_val = 0.0
    tot_ent = 0.0
    tot_kl = 0.0
    mb_count = 0

    try:
        for mb_start in range(0, len(order), mb_size):
            mb_idx = order[mb_start : mb_start + mb_size]
            optimizer.zero_grad(set_to_none=True)
            mb_n = len(mb_idx)
            mb_pol = 0.0
            mb_val = 0.0
            mb_ent = 0.0
            mb_kl = 0.0

            for u_start in range(0, mb_n, micro_size):
                u_idx = mb_idx[u_start : u_start + micro_size]
                scale_w = len(u_idx) / mb_n
                sub = [samples[int(i)] for i in u_idx]
                batch = collate_decisions(
                    [s.decision for s in sub],
                    device=device,
                    expected_globs=model.globs,
                    expected_card_nums=model.card_nums,
                    expected_opts=model.opts,
                    play_payoff=meta.play_payoff,
                )
                act_t = torch.tensor([s.action for s in sub], dtype=torch.long, device=device)
                old_lp_t = torch.tensor(
                    [s.old_log_prob for s in sub], dtype=torch.float32, device=device
                )
                adv_t = torch.tensor(
                    [norm_advs[int(i)] for i in u_idx], dtype=torch.float32, device=device
                )
                ret_t = torch.tensor([s.ret for s in sub], dtype=torch.float32, device=device)

                if amp_enabled:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, values = model(batch)
                else:
                    logits, values = model(batch)

                logits_f = logits.float()
                values_f = values.float()
                log_probs_all = F.log_softmax(logits_f, dim=-1)
                probs_all = torch.exp(log_probs_all) * batch["option_mask"].float()
                # Avoid 0 * -inf NaN on masked options
                safe_lp = torch.where(
                    batch["option_mask"], log_probs_all, torch.zeros_like(log_probs_all)
                )
                entropy = -(probs_all * safe_lp).sum(dim=-1).mean()

                new_lp = log_probs_all.gather(1, act_t.unsqueeze(1)).squeeze(1)
                log_ratio = new_lp - old_lp_t
                ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * adv_t
                policy_loss = -torch.minimum(surr1, surr2).mean()
                value_loss = 0.5 * ((values_f - ret_t) ** 2).mean()
                loss = (
                    policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
                ) * scale_w
                loss.backward()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                mb_pol += float(policy_loss.item()) * scale_w
                mb_val += float(value_loss.item()) * scale_w
                mb_ent += float(entropy.item()) * scale_w
                mb_kl += float(approx_kl.item()) * scale_w
                del batch, logits, values, loss

            if trainable_params:
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                optimizer.step()

            tot_pol += mb_pol
            tot_val += mb_val
            tot_ent += mb_ent
            tot_kl += mb_kl
            mb_count += 1
            if cfg.target_kl > 0 and mb_kl > 1.5 * cfg.target_kl:
                break
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.eval()

    denom = max(1, mb_count)
    return {
        "policy_loss": tot_pol / denom,
        "value_loss": tot_val / denom,
        "entropy": tot_ent / denom,
        "approx_kl": tot_kl / denom,
    }


def train_ppo_lora_pilot(
    *,
    env: NativeRustEnv,
    evaluator: PairedEvaluator,
    leader_id: str,
    candidate_decks: list[Deck],
    init_adapter_path: Path | None,
    out_dir: Path,
    cfg: PPOLoRAConfig,
    seed_prefix: str = "ppo",
    rng_seed: int = 42,
    on_iter: Callable[[int, int, dict[str, Any]], None] | None = None,
    on_rollout_progress: Callable[[int, int, int, int, int], None] | None = None,
) -> dict[str, Any]:
    """Fine-tune a PyTorch LoRA pilot on `candidate_decks` with regression guard."""
    if not candidate_decks:
        raise ValueError("candidate_decks must be non-empty.")

    out_dir.mkdir(parents=True, exist_ok=True)
    device = evaluator.device
    use_amp = evaluator.use_amp
    rng = np.random.default_rng(rng_seed)

    ref_model: CompactScorerPyTorch | None = None
    ref_meta: LoadedPackMeta | None = None
    owns_ref = False
    model: CompactScorerPyTorch | None = None
    meta: LoadedPackMeta | None = None
    trainable: list[torch.nn.Parameter] | None = None
    optimizer: torch.optim.Optimizer | None = None
    league_snapshot: tuple[CompactScorerPyTorch, LoadedPackMeta] | None = None
    samples: list[PPOTrajectorySample] = []

    try:
        # Keep an isolated frozen reference copy (never alias an evictable specialist cache entry).
        if init_adapter_path is not None and init_adapter_path.is_file():
            ref_model, ref_meta = load_compact_pack(
                evaluator.base_pack_path,
                init_adapter_path,
                device=device,
                env_card_rows=evaluator.env_card_rows,
            )
            owns_ref = True
        else:
            existing_ad = evaluator.adapter_path_for(leader_id)
            if existing_ad is not None:
                ref_model, ref_meta = load_compact_pack(
                    evaluator.base_pack_path,
                    existing_ad,
                    device=device,
                    env_card_rows=evaluator.env_card_rows,
                )
                owns_ref = True
            else:
                ref_model, ref_meta = evaluator.base_model, evaluator.base_meta
                owns_ref = False
        ref_model.eval()
        league_snapshot = (ref_model, ref_meta)

        model, meta = build_trainable_pilot(
            evaluator.base_pack_path,
            init_adapter_path,
            evaluator.env_card_rows,
            device=device,
            rank=cfg.rank,
            alpha=cfg.alpha,
        )
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("No trainable LoRA parameters found.")

        optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=0.0)
        effective_games_per_batch = (
            max(cfg.games_per_batch, min(evaluator.batch_size, 1024))
            if cfg.games_per_batch >= 32
            else cfg.games_per_batch
        )

        opponents = list(evaluator.meta_opponents)
        base_opp_weights = np.array(
            [
                float(o.weight) if (math.isfinite(float(o.weight)) and float(o.weight) > 0.0) else 0.0
                for o in opponents
            ],
            dtype=np.float64,
        )
        opp_ids = [o.id for o in opponents]
        ema_opp_wr: dict[str, float] = {}
        last_pfsp_weights = compute_pfsp_weights(
            base_opp_weights,
            opp_ids,
            ema_opp_wr,
            pfsp_alpha=cfg.pfsp_alpha,
            pfsp_power=cfg.pfsp_power,
        )
        best_rollout_wr = -1.0
        stale_iters = 0
        early_stopped = False

        iter_logs: list[dict[str, Any]] = []
        for it in range(cfg.iterations):
            frac = it / max(1, cfg.iterations - 1) if cfg.iterations > 1 else 1.0
            lr = cfg.lr + (cfg.lr_final - cfg.lr) * frac
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            if cfg.pfsp_alpha > 0.0 and opponents:
                pfsp_weights = compute_pfsp_weights(
                    base_opp_weights,
                    opp_ids,
                    ema_opp_wr,
                    pfsp_alpha=cfg.pfsp_alpha,
                    pfsp_power=cfg.pfsp_power,
                )
                last_pfsp_weights = pfsp_weights
                weight_override: np.ndarray | None = pfsp_weights
            else:
                weight_override = None
                if opponents:
                    b_sum = float(base_opp_weights.sum())
                    last_pfsp_weights = (
                        base_opp_weights / b_sum
                        if (math.isfinite(b_sum) and b_sum > 0.0)
                        else np.full(len(opponents), 1.0 / len(opponents), dtype=np.float64)
                    )

            last_heartbeat_t = time.monotonic()

            def _rollout_cb(
                delta_g: int,
                dec_done: int,
                target_dec: int,
                _it1: int = it + 1,
            ) -> None:
                nonlocal last_heartbeat_t
                if on_rollout_progress is not None:
                    on_rollout_progress(_it1, cfg.iterations, delta_g, dec_done, target_dec)
                now_h = time.monotonic()
                if dec_done < target_dec and (now_h - last_heartbeat_t) >= 30.0:
                    last_heartbeat_t = now_h
                    pct = (dec_done / max(1, target_dec)) * 100.0
                    print(
                        f"[ppo-lora] iter {_it1}/{cfg.iterations} rollout "
                        f"{dec_done}/{target_dec} dec ({pct:.0f}%)",
                        flush=True,
                    )

            samples, r_stats = _collect_rollout(
                env,
                evaluator,
                model,
                meta,
                league_snapshot,
                candidate_decks,
                opponents,
                target_decisions=cfg.decisions_per_iter,
                games_per_batch=effective_games_per_batch,
                league_prob=cfg.league_prob,
                gamma=cfg.gamma,
                lam=cfg.lam,
                rng=rng,
                seed_prefix=f"{seed_prefix}-it{it}",
                opp_weight_overrides=weight_override,
                opponent_greedy_prob=cfg.opponent_greedy_prob,
                opponent_temperature=cfg.opponent_temperature,
                on_progress=_rollout_cb,
            )
            per_opp_wr = r_stats.get("per_opp_wr", {})
            if isinstance(per_opp_wr, dict):
                for oid, wr in per_opp_wr.items():
                    wr_f = float(wr)
                    if oid in ema_opp_wr:
                        ema_opp_wr[oid] = 0.3 * wr_f + 0.7 * ema_opp_wr[oid]
                    else:
                        ema_opp_wr[oid] = wr_f

            last_metrics: dict[str, float] = {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
            }
            if samples:
                for _ in range(cfg.ppo_epochs):
                    last_metrics = ppo_update_epoch(
                        model,
                        meta,
                        optimizer,
                        samples,
                        cfg,
                        device=device,
                        rng=rng,
                        use_amp=use_amp,
                    )
                    if cfg.target_kl > 0 and last_metrics["approx_kl"] > 1.5 * cfg.target_kl:
                        break
            samples.clear()
            if device.type == "cuda" and getattr(evaluator, "_evicted_since_empty_cache", False):
                torch.cuda.empty_cache()
                evaluator._evicted_since_empty_cache = False

            log_entry = {"iter": it, "lr": lr, **r_stats, **last_metrics}
            iter_logs.append(log_entry)
            if on_iter is not None:
                on_iter(it + 1, cfg.iterations, log_entry)
            rollout_wr = float(r_stats["rollout_wr"])
            approx_kl = float(last_metrics.get("approx_kl", 0.0))
            print(
                f"[ppo-lora] iter {it + 1}/{cfg.iterations} lr={lr:.2e} "
                f"rollout_wr={rollout_wr:.3f} dec={int(r_stats['decisions'])} "
                f"kl={approx_kl:.4f}",
                flush=True,
            )

            if cfg.early_stop_patience > 0 and it >= max(2, cfg.iterations // 2):
                if approx_kl < 0.003 and rollout_wr <= best_rollout_wr + 0.005:
                    stale_iters += 1
                else:
                    stale_iters = 0
                    best_rollout_wr = max(best_rollout_wr, rollout_wr)
                if stale_iters >= cfg.early_stop_patience:
                    print(
                        f"[ppo-lora] early stop at iter {it + 1}/{cfg.iterations} "
                        f"(rollout_wr={rollout_wr:.3f}, best={best_rollout_wr:.3f}, kl={approx_kl:.4f})",
                        flush=True,
                    )
                    early_stopped = True
                    if on_iter is not None and (it + 1) < cfg.iterations:
                        on_iter(cfg.iterations, cfg.iterations, {**log_entry, "early_stopped": True})
                    break
            elif rollout_wr > best_rollout_wr:
                best_rollout_wr = rollout_wr

        # Save candidate LoRA state & export adapter JSON
        cand_pt = out_dir / f"lora-{leader_id.lower()}-candidate.pt"
        torch.save(lora_state_dict(model), cand_pt)
        cand_adapter = out_dir / f"scorer-adapter-{leader_id.lower()}-candidate.json"
        anchor_deck = candidate_decks[0]
        export_lora_adapter(
            model,
            meta,
            anchor_deck.short_id(),
            anchor_deck.leader,
            anchor_deck.cards,
            cand_adapter,
            source=f"optcg-deck-optimizer:{seed_prefix}",
        )

        # Release optimizer states before guard evaluation to lower peak VRAM
        optimizer.zero_grad(set_to_none=True)
        del optimizer
        optimizer = None
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Regression guard: compare candidate pilot vs reference pilot on identical paired seeds
        eval_prefix = f"{seed_prefix}-guard"
        new_evals = evaluator.evaluate_many(
            candidate_decks,
            cfg.eval_seeds,
            eval_prefix,
            candidate_model=model,
            candidate_meta=meta,
        )
        old_evals = evaluator.evaluate_many(
            candidate_decks,
            cfg.eval_seeds,
            eval_prefix,
            candidate_model=ref_model,
            candidate_meta=ref_meta,
        )
        merged_new: dict[str, int] = {}
        merged_old: dict[str, int] = {}
        for idx, (nr, or_) in enumerate(zip(new_evals, old_evals)):
            for k, v in nr.per_game_outcomes.items():
                merged_new[f"d{idx}|{k}"] = v
            for k, v in or_.per_game_outcomes.items():
                merged_old[f"d{idx}|{k}"] = v
        diff = paired_difference(merged_new, merged_old)
        promoted = diff.n_pairs > 0 and diff.delta >= 0.0

        promoted_adapter_path: str | None = None
        if promoted:
            final_adapter = out_dir / f"scorer-adapter-{leader_id.lower()}.json"
            tmp_final = final_adapter.with_suffix(final_adapter.suffix + ".tmp")
            tmp_final.write_bytes(cand_adapter.read_bytes())
            tmp_final.replace(final_adapter)
            promoted_adapter_path = str(final_adapter)
            print(
                f"[ppo-lora] PROMOTED new LoRA pilot (Δ={diff.delta:+.4f} ± {diff.se:.4f}, z={diff.z_score:.2f})",
                flush=True,
            )
        else:
            print(
                f"[ppo-lora] KEPT previous pilot (new Δ={diff.delta:+.4f} ± {diff.se:.4f}, z={diff.z_score:.2f})",
                flush=True,
            )

        return {
            "promoted": promoted,
            "promoted_adapter_path": promoted_adapter_path,
            "candidate_adapter_path": str(cand_adapter),
            "candidate_pt_path": str(cand_pt),
            "pilot_delta_wr": diff.delta,
            "pilot_delta_se": diff.se,
            "pilot_delta_z": diff.z_score,
            "pilot_pairs": diff.n_pairs,
            "early_stopped": early_stopped,
            "final_pfsp_weights": {
                oid: float(w) for oid, w in zip(opp_ids, last_pfsp_weights.tolist())
            },
            "iterations": iter_logs,
        }
    finally:
        samples.clear()
        del samples
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            del optimizer
        del league_snapshot, trainable, model, meta
        if owns_ref:
            del ref_model, ref_meta
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _resolve_opponent_cards(
    opp: MetaOpponent,
    env: NativeRustEnv,
    catalog: CardCatalog,
) -> dict[str, int] | None:
    """Resolve an opponent's decklist from explicit cards, variants, env assets, or catalog."""
    if opp.cards:
        return dict(opp.cards)
    if opp.variant_decks and opp.variant_decks[0]:
        return dict(opp.variant_decks[0])
    assets = env.assets()
    assets_decks = assets.get("decks", {}) if isinstance(assets, dict) else {}
    entry = assets_decks.get(opp.id) if isinstance(assets_decks, dict) else None
    if isinstance(entry, dict):
        counts = entry.get("counts")
        if isinstance(counts, dict) and counts:
            resolved = {str(k).strip().upper(): int(v) for k, v in counts.items() if int(v) > 0}
            if resolved:
                return resolved
        raw_cards = entry.get("cards")
        if isinstance(raw_cards, dict) and raw_cards:
            resolved = {str(k).strip().upper(): int(v) for k, v in raw_cards.items() if int(v) > 0}
            if resolved:
                return resolved
        if isinstance(raw_cards, list) and raw_cards:
            tallied: dict[str, int] = {}
            for cid in raw_cards:
                key = str(cid).strip().upper()
                if key:
                    tallied[key] = tallied.get(key, 0) + 1
            if tallied:
                return tallied
    default_deck = catalog.default_community_deck(opp.leader)
    if default_deck is not None and default_deck.cards:
        return dict(default_deck.cards)
    return None


def run_counter_adaptation_stress_test(
    *,
    env: NativeRustEnv,
    evaluator: PairedEvaluator,
    champion: Deck,
    champion_model: CompactScorerPyTorch | None,
    champion_meta: LoadedPackMeta | None,
    top_k: int = 3,
    adapt_iters: int = 4,
    decisions_per_iter: int = 4096,
    eval_seeds: int = 32,
    seed_prefix: str = "counter",
    rng_seed: int = 77,
) -> dict[str, Any]:
    """Stress-test a champion deck by briefly counter-adapting top meta opponent pilots."""
    if top_k <= 0:
        return {"tested": 0, "rows": []}

    eligible: list[tuple[MetaOpponent, dict[str, int]]] = []
    for opp in evaluator.meta_opponents:
        if opp.is_mirror:
            continue
        resolved = _resolve_opponent_cards(opp, env, evaluator.catalog)
        if resolved:
            eligible.append((opp, resolved))
    eligible.sort(key=lambda pair: float(pair[0].weight), reverse=True)
    targets = eligible[:top_k]
    if not targets:
        return {"tested": 0, "rows": []}

    device = evaluator.device
    use_amp = evaluator.use_amp
    rng = np.random.default_rng(rng_seed)

    champ_m: CompactScorerPyTorch | None = None
    champ_meta: LoadedPackMeta | None = None
    owns_champ = False

    try:
        if champion_model is not None and champion_meta is not None:
            champ_m, champ_meta = champion_model, champion_meta
        else:
            evaluator.offload_specialists_to_cpu()
            champ_m, champ_meta = load_compact_pack(
                evaluator.base_pack_path,
                evaluator.adapter_path_for(champion.leader),
                device=device,
                env_card_rows=evaluator.env_card_rows,
            )
            owns_champ = True
        champ_m.eval()

        champ_as_opp = MetaOpponent(
            id=champion.short_id(),
            name=f"Champion ({champion.leader})",
            leader=champion.leader,
            weight=1.0,
            cards=dict(champion.cards),
            is_mirror=False,
        )

        rows: list[dict[str, Any]] = []
        for idx, (opp, opp_cards) in enumerate(targets):
            opp_deck = Deck(leader=opp.leader, cards=dict(opp_cards))
            opp_eval = MetaOpponent(
                id=opp.id,
                name=opp.name,
                leader=opp.leader,
                weight=1.0,
                cards=dict(opp_cards),
                is_mirror=False,
            )
            eval_prefix = f"{seed_prefix}-{idx}-eval"
            before_res = evaluator.evaluate(
                champion,
                eval_seeds,
                eval_prefix,
                candidate_model=champ_m,
                candidate_meta=champ_meta,
                opponents=[opp_eval],
            )
            before_wr = float(before_res.weighted_wr)

            adapt_cfg = PPOLoRAConfig(
                iterations=max(0, int(adapt_iters)),
                decisions_per_iter=max(1, int(decisions_per_iter)),
                eval_seeds=max(1, int(eval_seeds)),
                games_per_batch=min(
                    evaluator.batch_size, max(1, min(256, int(decisions_per_iter)))
                ),
                minibatch=min(512, max(1, int(decisions_per_iter))),
                microbatch=min(256, max(1, int(decisions_per_iter))),
            )
            opp_model: CompactScorerPyTorch | None = None
            opp_meta: LoadedPackMeta | None = None
            optimizer: torch.optim.Optimizer | None = None
            samples: list[PPOTrajectorySample] = []

            try:
                evaluator.offload_specialists_to_cpu()
                init_ad = evaluator.adapter_path_for(opp.leader)
                opp_model, opp_meta = build_trainable_pilot(
                    evaluator.base_pack_path,
                    init_ad,
                    evaluator.env_card_rows,
                    device=device,
                    rank=adapt_cfg.rank,
                    alpha=adapt_cfg.alpha,
                )
                trainable = [p for p in opp_model.parameters() if p.requires_grad]
                if trainable and adapt_cfg.iterations > 0:
                    optimizer = torch.optim.AdamW(trainable, lr=adapt_cfg.lr, weight_decay=0.0)
                    for it in range(adapt_cfg.iterations):
                        samples, _ = _collect_rollout(
                            env,
                            evaluator,
                            opp_model,
                            opp_meta,
                            None,
                            [opp_deck],
                            [champ_as_opp],
                            target_decisions=adapt_cfg.decisions_per_iter,
                            games_per_batch=adapt_cfg.games_per_batch,
                            league_prob=0.0,
                            gamma=adapt_cfg.gamma,
                            lam=adapt_cfg.lam,
                            rng=rng,
                            seed_prefix=f"{seed_prefix}-{idx}-it{it}",
                            opponent_greedy_prob=adapt_cfg.opponent_greedy_prob,
                            opponent_temperature=adapt_cfg.opponent_temperature,
                            fixed_opponent_model=(champ_m, champ_meta),
                        )
                        if samples:
                            for _ in range(adapt_cfg.ppo_epochs):
                                m = ppo_update_epoch(
                                    opp_model,
                                    opp_meta,
                                    optimizer,
                                    samples,
                                    adapt_cfg,
                                    device=device,
                                    rng=rng,
                                    use_amp=use_amp,
                                )
                                if (
                                    adapt_cfg.target_kl > 0
                                    and m["approx_kl"] > 1.5 * adapt_cfg.target_kl
                                ):
                                    break
                        samples.clear()
                    optimizer.zero_grad(set_to_none=True)
                    del optimizer
                    optimizer = None
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                opp_key = opp.leader.upper()
                had_prev = opp_key in evaluator._specialist_cache
                prev_entry = evaluator._specialist_cache.get(opp_key)
                evaluator._specialist_cache[opp_key] = (opp_model, opp_meta)
                evaluator._specialist_cache.move_to_end(opp_key)
                try:
                    after_res = evaluator.evaluate(
                        champion,
                        eval_seeds,
                        eval_prefix,
                        candidate_model=champ_m,
                        candidate_meta=champ_meta,
                        opponents=[opp_eval],
                    )
                finally:
                    if had_prev and prev_entry is not None:
                        evaluator._specialist_cache[opp_key] = prev_entry
                        evaluator._specialist_cache.move_to_end(opp_key)
                    else:
                        evaluator._specialist_cache.pop(opp_key, None)

                after_wr = float(after_res.weighted_wr)
                rows.append(
                    {
                        "opponent_id": opp.id,
                        "opponent_name": opp.name,
                        "leader": opp.leader,
                        "before_wr": before_wr,
                        "after_wr": after_wr,
                        "delta_wr": after_wr - before_wr,
                        "games": int(after_res.total_games),
                    }
                )
            finally:
                samples.clear()
                del samples
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    del optimizer
                del opp_model, opp_meta
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        return {"tested": len(rows), "rows": rows}
    finally:
        if owns_champ:
            del champ_m, champ_meta
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
