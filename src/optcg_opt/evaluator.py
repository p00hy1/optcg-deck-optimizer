"""GPU-batched paired-seed evaluator with specialist opponent routing and card tracking."""

from __future__ import annotations

import datetime as dt
import json
import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import MetaOpponent
from .env import NativeRustEnv
from .legality import CardCatalog, Deck
from .model import (
    CompactScorerPyTorch,
    LoadedPackMeta,
    autocast_bfloat16_enabled,
    load_compact_pack,
    maybe_compile_model,
    score_decisions_batch,
)


def _resolve_variant_decks(opp: MetaOpponent, variant_split: str) -> list[dict[str, int] | None]:
    """Select opponent decklist variants for the requested split (`train` or `blind`)."""
    if variant_split == "blind":
        if opp.blind_variant_decks:
            return list(opp.blind_variant_decks)
        if opp.variant_decks:
            return list(opp.variant_decks)
    if variant_split == "train" and opp.variant_decks:
        return list(opp.variant_decks)
    return [opp.cards]


@dataclass
class MatchupStats:
    opponent_id: str
    opponent_name: str
    weight: float
    is_mirror: bool
    games: int = 0
    wins: int = 0
    p1_games: int = 0
    p1_wins: int = 0
    p2_games: int = 0
    p2_wins: int = 0
    truncated: int = 0

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games > 0 else 0.0

    @property
    def p1_win_rate(self) -> float:
        return self.p1_wins / self.p1_games if self.p1_games > 0 else 0.0

    @property
    def p2_win_rate(self) -> float:
        return self.p2_wins / self.p2_games if self.p2_games > 0 else 0.0


@dataclass
class CardGameStats:
    total_games: int = 0
    opening_games: int = 0
    opening_wins: int = 0
    drawn_games: int = 0
    drawn_wins: int = 0
    played_games: int = 0
    played_wins: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_games": self.total_games,
            "opening_games": self.opening_games,
            "opening_wins": self.opening_wins,
            "opening_wr": (self.opening_wins / self.opening_games) if self.opening_games else None,
            "drawn_games": self.drawn_games,
            "drawn_wins": self.drawn_wins,
            "drawn_wr": (self.drawn_wins / self.drawn_games) if self.drawn_games else None,
            "played_games": self.played_games,
            "played_wins": self.played_wins,
            "played_wr": (self.played_wins / self.played_games) if self.played_games else None,
            "play_rate": (self.played_games / self.total_games) if self.total_games else 0.0,
        }


@dataclass
class CapturedTrace:
    filename: str
    opponent_id: str
    opponent_name: str
    cand_seat: str
    won: bool
    turns: int
    jsonl_text: str


@dataclass
class EvalResult:
    deck: Deck
    weighted_wr: float
    weighted_se: float
    ci95_low: float
    ci95_high: float
    total_games: int
    total_truncated: int
    per_matchup: list[MatchupStats] = field(default_factory=list)
    per_game_outcomes: dict[str, int] = field(default_factory=dict)
    card_stats: dict[str, CardGameStats] = field(default_factory=dict)
    traces: list[CapturedTrace] = field(default_factory=list)


def allocate_seeds_by_weight(
    opponents: list[MetaOpponent],
    total_seeds: int,
    seed_prefix: str,
) -> dict[str, list[str]]:
    """Allocate integer seed counts across opponents proportionally (minimum 1 each when possible)."""
    n_opp = len(opponents)
    if n_opp == 0 or total_seeds <= 0:
        return {}
    weights = np.array(
        [
            float(o.weight) if (math.isfinite(float(o.weight)) and float(o.weight) > 0.0) else 0.0
            for o in opponents
        ],
        dtype=np.float64,
    )
    if weights.sum() <= 0:
        weights[:] = 1.0
    weights /= weights.sum()

    # Exact weighted allocation with floor=1 if total_seeds >= n_opp
    counts = np.zeros(n_opp, dtype=np.int64)
    if total_seeds >= n_opp:
        counts[:] = 1
        rem = total_seeds - n_opp
    else:
        rem = total_seeds
    if rem > 0:
        raw = weights * rem
        floors = np.floor(raw).astype(np.int64)
        counts += floors
        leftover = int(rem - floors.sum())
        if leftover > 0:
            order = np.argsort(-(raw - floors), kind="stable")
            for idx in order[:leftover]:
                counts[idx] += 1

    out: dict[str, list[str]] = {}
    for opp, cnt in zip(opponents, counts):
        out[opp.id] = [f"{seed_prefix}-{opp.leader}-{i}" for i in range(int(cnt))]
    return out


def format_replay_jsonl(
    *,
    cand_deck: Deck,
    opp: MetaOpponent,
    cand_seat: str,
    seed: str,
    winner: str,
    raw_trace: dict[str, Any],
    opp_cards: dict[str, int] | None = None,
) -> str:
    """Format a Rust game trace into Open OPTCG v2 `.jsonl` web replay format."""
    opp_seat = "p2" if cand_seat == "p1" else "p1"
    config: dict[str, Any] = {
        "p1Deck": cand_deck.short_id() if cand_seat == "p1" else opp.id,
        "p2Deck": cand_deck.short_id() if cand_seat == "p2" else opp.id,
        "p1Controller": "scorer",
        "p2Controller": "scorer",
        "seed": seed,
        "startingPlayer": "p1",
        f"{cand_seat}CustomDeck": {
            "id": cand_deck.short_id(),
            "leader": cand_deck.leader,
            "cards": dict(cand_deck.cards),
        },
    }
    effective_opp_cards = opp_cards if opp_cards is not None else opp.cards
    if effective_opp_cards:
        config[f"{opp_seat}CustomDeck"] = {
            "id": opp.id,
            "leader": opp.leader,
            "cards": dict(effective_opp_cards),
        }
    if "timeLimit" in raw_trace:
        config["timeLimit"] = raw_trace["timeLimit"]

    header = {
        "kind": "header",
        "version": 2,
        "exportedAt": dt.datetime.now(dt.UTC).isoformat(),
        "config": config,
        "rules": raw_trace.get("rules", {}),
        "events": [],
        "scorer": {
            "checkpoint": "optcg-deck-optimizer",
            "seat": cand_seat,
            "won": winner == cand_seat,
            "opponent": opp.id,
        },
    }
    lines = [header]
    for action in raw_trace.get("actions", []):
        lines.append(
            {
                "kind": "decision",
                "revision": action["revision"],
                "actionId": action["actionId"],
                "turn": action["turn"],
                "player": action["player"],
                "stateHash": "",
                "events": [],
            }
        )
    return "\n".join(json.dumps(line) for line in lines) + "\n"


def _select_balanced_traces(
    deck: Deck,
    win_candidates: list[tuple[dict[str, Any], dict[str, Any]]],
    loss_candidates: list[tuple[dict[str, Any], dict[str, Any]]],
    limit: int,
) -> list[CapturedTrace]:
    """Select balanced win/loss traces, backfilling from the other outcome if scarce."""
    if limit <= 0:
        return []
    win_target = (limit + 1) // 2
    loss_target = limit // 2

    chosen: list[tuple[bool, dict[str, Any], dict[str, Any]]] = []
    w_idx = 0
    l_idx = 0
    w_used = 0
    l_used = 0
    while len(chosen) < limit and (w_idx < len(win_candidates) or l_idx < len(loss_candidates)):
        progressed = False
        if w_used < win_target and w_idx < len(win_candidates):
            job, res = win_candidates[w_idx]
            w_idx += 1
            w_used += 1
            chosen.append((True, job, res))
            progressed = True
        if len(chosen) >= limit:
            break
        if l_used < loss_target and l_idx < len(loss_candidates):
            job, res = loss_candidates[l_idx]
            l_idx += 1
            l_used += 1
            chosen.append((False, job, res))
            progressed = True
        if not progressed:
            break

    while len(chosen) < limit and w_idx < len(win_candidates):
        job, res = win_candidates[w_idx]
        w_idx += 1
        chosen.append((True, job, res))
    while len(chosen) < limit and l_idx < len(loss_candidates):
        job, res = loss_candidates[l_idx]
        l_idx += 1
        chosen.append((False, job, res))

    traces: list[CapturedTrace] = []
    for won, job, res in chosen:
        opp: MetaOpponent = job["opp"]
        cand_seat = job["cand_seat"]
        outcome_tag = "win" if won else "loss"
        fname = f"{deck.leader}_{opp.leader}_{cand_seat}_{outcome_tag}_{job['slot_id']}.jsonl"
        traces.append(
            CapturedTrace(
                filename=fname,
                opponent_id=opp.id,
                opponent_name=opp.name,
                cand_seat=cand_seat,
                won=won,
                turns=int(res.get("turn", 0)),
                jsonl_text=format_replay_jsonl(
                    cand_deck=deck,
                    opp=opp,
                    cand_seat=cand_seat,
                    seed=job["seed"],
                    winner=res["winner"],
                    raw_trace=res["trace"],
                    opp_cards=job.get("opp_cards"),
                ),
            )
        )
    return traces


def _default_max_gpu_specialists(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 24
    try:
        total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    except (RuntimeError, ValueError, AttributeError, OSError):
        return 12
    if total_gb >= 14.0:
        return 24
    if total_gb >= 8.0:
        return 12
    return 6


class PairedEvaluator:
    """High-throughput GPU-batched paired-seed evaluator against weighted Meta + Mirror."""

    def __init__(
        self,
        env: NativeRustEnv,
        catalog: CardCatalog,
        base_pack_path: Path,
        adapters_dir: Path,
        meta_opponents: list[MetaOpponent],
        *,
        device: torch.device,
        batch_size: int = 512,
        use_amp: bool | None = None,
        use_compile: bool = False,
        max_gpu_specialists: int | None = None,
        on_games_delta: Callable[[int, int, int], None] | None = None,
    ) -> None:
        self.env = env
        self.catalog = catalog
        self.base_pack_path = Path(base_pack_path)
        self.adapters_dir = Path(adapters_dir)
        self.meta_opponents = list(meta_opponents)
        self.device = device
        if self.device.type == "cuda" and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        self.batch_size = max(1, int(batch_size))
        self.use_amp = (
            autocast_bfloat16_enabled(device, True)
            if use_amp is None
            else autocast_bfloat16_enabled(device, bool(use_amp))
        )
        self.use_compile = bool(use_compile)
        resolved_cap = (
            _default_max_gpu_specialists(device)
            if max_gpu_specialists is None
            else max(1, int(max_gpu_specialists))
        )
        self.max_gpu_specialists = resolved_cap
        self.on_games_delta = on_games_delta
        self._max_cpu_specialists = max(24, self.max_gpu_specialists * 2)
        self._evicted_since_empty_cache = False
        self.env_card_rows: dict[str, int] = env.assets()["cardRows"]
        self.row_to_card_id: list[str] = env.card_row_to_id()

        # Load base model once (kept pinned outside the evictable specialist cache)
        base_model, self.base_meta = load_compact_pack(
            self.base_pack_path,
            None,
            device=self.device,
            env_card_rows=self.env_card_rows,
        )
        self.base_model = maybe_compile_model(
            base_model, self.device, use_compile=self.use_compile
        )
        self._specialist_cache: OrderedDict[str, tuple[CompactScorerPyTorch, LoadedPackMeta]] = (
            OrderedDict()
        )
        self._specialist_cpu_cache: OrderedDict[str, tuple[CompactScorerPyTorch, LoadedPackMeta]] = (
            OrderedDict()
        )

    def adapter_path_for(self, leader_id: str) -> Path | None:
        p = self.adapters_dir / f"scorer-adapter-{leader_id.lower()}.json"
        return p if p.is_file() else None

    def _evict_if_needed(self, pinned: set[str] | None = None) -> None:
        pinned_keys = pinned or set()
        while len(self._specialist_cache) >= self.max_gpu_specialists:
            evict_key: str | None = None
            for k in self._specialist_cache:
                if k not in pinned_keys:
                    evict_key = k
                    break
            if evict_key is None:
                break
            old_model, old_meta = self._specialist_cache.pop(evict_key)
            if self.device.type == "cuda":
                old_model.to("cpu")
                self._evicted_since_empty_cache = True
            self._specialist_cpu_cache[evict_key] = (old_model, old_meta)
            self._specialist_cpu_cache.move_to_end(evict_key)
            while len(self._specialist_cpu_cache) > self._max_cpu_specialists:
                self._specialist_cpu_cache.popitem(last=False)

    def _get_specialist_with_pins(
        self, leader_id: str, pinned: set[str] | None = None
    ) -> tuple[CompactScorerPyTorch, LoadedPackMeta]:
        key = leader_id.upper()
        if key in self._specialist_cache:
            self._specialist_cache.move_to_end(key)
            return self._specialist_cache[key]
        if key in self._specialist_cpu_cache:
            self._evict_if_needed(pinned)
            model, meta = self._specialist_cpu_cache.pop(key)
            if self.device.type == "cuda":
                model.to(self.device)
            self._specialist_cache[key] = (model, meta)
            return model, meta
        ad = self.adapter_path_for(key)
        if ad is None:
            return self.base_model, self.base_meta
        self._evict_if_needed(pinned)
        loaded_model, loaded_meta = load_compact_pack(
            self.base_pack_path,
            ad,
            device=self.device,
            env_card_rows=self.env_card_rows,
        )
        loaded = (
            maybe_compile_model(loaded_model, self.device, use_compile=self.use_compile),
            loaded_meta,
        )
        self._specialist_cache[key] = loaded
        return loaded

    def get_specialist(self, leader_id: str) -> tuple[CompactScorerPyTorch, LoadedPackMeta]:
        """Return specialist model for `leader_id`, offloading LRU models when over cap."""
        return self._get_specialist_with_pins(leader_id, pinned=None)

    def offload_specialists_to_cpu(self) -> None:
        """Move all cached specialist models off GPU VRAM into the CPU cache."""
        while self._specialist_cache:
            key, (model, meta) = self._specialist_cache.popitem(last=False)
            if self.device.type == "cuda":
                model.to("cpu")
                self._evicted_since_empty_cache = True
            self._specialist_cpu_cache[key] = (model, meta)
            self._specialist_cpu_cache.move_to_end(key)
        while len(self._specialist_cpu_cache) > self._max_cpu_specialists:
            self._specialist_cpu_cache.popitem(last=False)
        if self.device.type == "cuda" and self._evicted_since_empty_cache:
            torch.cuda.empty_cache()
            self._evicted_since_empty_cache = False

    def clear_specialist_cache(self) -> None:
        """Drop all cached specialist models from GPU and CPU memory."""
        had_gpu = bool(self._specialist_cache)
        self._specialist_cache.clear()
        self._specialist_cpu_cache.clear()
        self._evicted_since_empty_cache = False
        if self.device.type == "cuda" and had_gpu:
            torch.cuda.empty_cache()

    def evaluate(
        self,
        deck: Deck,
        total_seeds: int,
        seed_prefix: str,
        *,
        candidate_model: CompactScorerPyTorch | None = None,
        candidate_meta: LoadedPackMeta | None = None,
        opponents: list[MetaOpponent] | None = None,
        seed_map: dict[str, list[str]] | None = None,
        record_traces_count: int = 0,
        track_cards: bool = False,
        sample: bool = False,
        rng_seed: int = 0,
        variant_split: str = "train",
    ) -> EvalResult:
        """Evaluate `deck` against weighted opponents on balanced paired seeds."""
        results = self.evaluate_many(
            [deck],
            total_seeds,
            seed_prefix,
            candidate_model=candidate_model,
            candidate_meta=candidate_meta,
            opponents=opponents,
            seed_map=seed_map,
            record_traces_count=record_traces_count,
            track_cards=track_cards,
            sample=sample,
            rng_seed=rng_seed,
            variant_split=variant_split,
        )
        return results[0]

    def evaluate_many(
        self,
        decks: list[Deck],
        total_seeds: int,
        seed_prefix: str,
        *,
        candidate_model: CompactScorerPyTorch | None = None,
        candidate_meta: LoadedPackMeta | None = None,
        opponents: list[MetaOpponent] | None = None,
        seed_map: dict[str, list[str]] | None = None,
        record_traces_count: int = 0,
        track_cards: bool = False,
        sample: bool = False,
        rng_seed: int = 0,
        variant_split: str = "train",
    ) -> list[EvalResult]:
        """Evaluate multiple candidate decks concurrently in one shared GPU batch loop."""
        if not decks:
            return []

        opps = opponents if opponents is not None else self.meta_opponents
        if seed_map is None:
            seed_map = allocate_seeds_by_weight(opps, total_seeds, seed_prefix)

        pinned_keys: set[str] = set()
        if candidate_model is None or candidate_meta is None:
            cand_key = decks[0].leader.upper()
            cand_m, cand_meta = self._get_specialist_with_pins(cand_key, pinned=pinned_keys)
            if cand_key in self._specialist_cache:
                pinned_keys.add(cand_key)
        else:
            cand_m, cand_meta = candidate_model, candidate_meta

        # Prepare per-deck accumulators
        matchup_maps: list[dict[str, MatchupStats]] = [
            {
                o.id: MatchupStats(
                    opponent_id=o.id,
                    opponent_name=o.name,
                    weight=o.weight,
                    is_mirror=o.is_mirror,
                )
                for o in opps
            }
            for _ in decks
        ]
        game_outcomes: list[dict[str, int]] = [{} for _ in decks]
        card_stats_list: list[dict[str, CardGameStats]] = [
            {cid: CardGameStats() for cid in d.cards} for d in decks
        ]
        trace_wins: list[list[tuple[dict[str, Any], dict[str, Any]]]] = [[] for _ in decks]
        trace_losses: list[list[tuple[dict[str, Any], dict[str, Any]]]] = [[] for _ in decks]
        trace_win_opps: list[set[str]] = [set() for _ in decks]
        trace_loss_opps: list[set[str]] = [set() for _ in decks]

        # Build job queue grouped by opponent to maximize GPU batch saturation
        jobs: list[dict[str, Any]] = []
        cand_assets = [
            (deck.short_id(), deck.to_deck_asset(seed_key=deck.leader)) for deck in decks
        ]
        next_slot_id = 1
        for opp in opps:
            seeds = seed_map.get(opp.id, [])
            if not seeds:
                continue
            variants = _resolve_variant_decks(opp, variant_split)
            opp_variant_assets = [
                Deck(leader=opp.leader, cards=vc).to_deck_asset(seed_key=f"opp-{opp.id}-v{vi}")
                if vc
                else None
                for vi, vc in enumerate(variants)
            ]
            opp_model_key = opp.leader.upper()
            for d_idx in range(len(decks)):
                cand_id, cand_asset = cand_assets[d_idx]
                for s_idx, seed in enumerate(seeds):
                    opp_cards = variants[s_idx % len(variants)]
                    opp_asset = opp_variant_assets[s_idx % len(opp_variant_assets)]
                    for cand_seat in ("p1", "p2"):
                        spec: dict[str, Any] = {
                            "id": next_slot_id,
                            "seed": seed,
                            "startingPlayer": "p1",
                            "record": record_traces_count > 0,
                        }
                        if cand_seat == "p1":
                            spec["p1"] = cand_id
                            spec["p1Deck"] = cand_asset
                            spec["p2"] = opp.id
                            if opp_asset is not None:
                                spec["p2Deck"] = opp_asset
                        else:
                            spec["p1"] = opp.id
                            if opp_asset is not None:
                                spec["p1Deck"] = opp_asset
                            spec["p2"] = cand_id
                            spec["p2Deck"] = cand_asset

                        jobs.append(
                            {
                                "slot_id": next_slot_id,
                                "d_idx": d_idx,
                                "opp": opp,
                                "opp_cards": opp_cards,
                                "opp_model_key": opp_model_key,
                                "cand_seat": cand_seat,
                                "seed": seed,
                                "game_key": f"{opp.id}|{s_idx}|{cand_seat}",
                                "spec": spec,
                            }
                        )
                        next_slot_id += 1

        if not jobs:
            return [
                EvalResult(d, 0.0, 0.0, 0.0, 0.0, 0, 0, list(mm.values()), {}, cs, [])
                for d, mm, cs in zip(decks, matchup_maps, card_stats_list)
            ]

        rng = np.random.default_rng(rng_seed)
        job_cursor = 0
        active_meta: dict[int, dict[str, Any]] = {}
        active_obs: dict[int, dict[str, Any]] = {}
        card_track: dict[int, dict[str, Any]] = {}
        batch_total = len(jobs)
        batch_done = 0
        unflushed = 0
        last_cb_t = time.monotonic()

        def _emit_games(force: bool = False) -> None:
            nonlocal unflushed, last_cb_t
            cb = self.on_games_delta
            if cb is None or unflushed <= 0:
                return
            now_m = time.monotonic()
            if force or (now_m - last_cb_t) >= 0.75 or batch_done >= batch_total:
                delta = unflushed
                unflushed = 0
                last_cb_t = now_m
                cb(delta, batch_done, batch_total)

        def _register_card_track(slot_id: int) -> None:
            if track_cards:
                card_track[slot_id] = {
                    "seen_t1": False,
                    "opening": set(),
                    "drawn": set(),
                    "played": set(),
                }

        def _record_done(job: dict[str, Any], res: dict[str, Any]) -> None:
            nonlocal batch_done, unflushed
            batch_done += 1
            unflushed += 1
            d_idx = job["d_idx"]
            opp: MetaOpponent = job["opp"]
            cand_seat = job["cand_seat"]
            ms = matchup_maps[d_idx][opp.id]
            if res.get("truncated") or res.get("winner") not in ("p1", "p2"):
                ms.truncated += 1
                card_track.pop(job["slot_id"], None)
                return
            won = res["winner"] == cand_seat
            ms.games += 1
            ms.wins += int(won)
            if cand_seat == "p1":
                ms.p1_games += 1
                ms.p1_wins += int(won)
            else:
                ms.p2_games += 1
                ms.p2_wins += int(won)
            game_outcomes[d_idx][job["game_key"]] = int(won)

            if track_cards and job["slot_id"] in card_track:
                ct = card_track.pop(job["slot_id"])
                cs_map = card_stats_list[d_idx]
                for cid, stats in cs_map.items():
                    stats.total_games += 1
                    if cid in ct["opening"]:
                        stats.opening_games += 1
                        stats.opening_wins += int(won)
                    if cid in ct["drawn"]:
                        stats.drawn_games += 1
                        stats.drawn_wins += int(won)
                    if cid in ct["played"]:
                        stats.played_games += 1
                        stats.played_wins += int(won)

            if record_traces_count > 0 and "trace" in res:
                pool = trace_wins[d_idx] if won else trace_losses[d_idx]
                seen_opps = trace_win_opps[d_idx] if won else trace_loss_opps[d_idx]
                # Preserve opponent diversity under opponent-grouped execution by replacing
                # a duplicate opponent entry once the pool reaches record_traces_count.
                if len(pool) < record_traces_count:
                    pool.append((job, res))
                    seen_opps.add(opp.id)
                elif opp.id not in seen_opps:
                    counts: dict[str, int] = {}
                    for p_job, _ in pool:
                        pid = p_job["opp"].id
                        counts[pid] = counts.get(pid, 0) + 1
                    dup_idx: int | None = None
                    for idx in range(len(pool) - 1, -1, -1):
                        if counts.get(pool[idx][0]["opp"].id, 0) > 1:
                            dup_idx = idx
                            break
                    if dup_idx is not None:
                        pool[dup_idx] = (job, res)
                        seen_opps.add(opp.id)

        def _fill_slots() -> None:
            nonlocal job_cursor
            while job_cursor < len(jobs) and len(active_meta) < self.batch_size:
                extra = jobs[job_cursor : job_cursor + (self.batch_size - len(active_meta))]
                job_cursor += len(extra)
                for j in extra:
                    active_meta[j["slot_id"]] = j
                    _register_card_track(j["slot_id"])
                for res in self.env.reset([j["spec"] for j in extra]):
                    if "error" in res:
                        raise RuntimeError(f"Rust env reset error: {res['error']}")
                    sid = res["id"]
                    if res["done"]:
                        _record_done(active_meta.pop(sid), res)
                    else:
                        active_obs[sid] = res

        try:
            _fill_slots()
            _emit_games()

            # Main batched step loop
            while active_obs:
                # Group active observations by model owner
                cand_group: list[tuple[int, dict[str, Any]]] = []
                opp_groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
                for sid, obs in active_obs.items():
                    j = active_meta[sid]
                    if obs["seat"] == j["cand_seat"]:
                        cand_group.append((sid, obs))
                        if track_cards and sid in card_track:
                            ct = card_track[sid]
                            cards_arr = obs["compact"]["cards"]
                            is_t1 = int(obs["turn"]) == 1 and not ct["seen_t1"]
                            for row in cards_arr:
                                c_idx = int(row[0])
                                z = int(row[1])
                                if 0 <= c_idx < len(self.row_to_card_id):
                                    cid = self.row_to_card_id[c_idx]
                                    if z == 1:
                                        ct["drawn"].add(cid)
                                        if is_t1:
                                            ct["opening"].add(cid)
                                    elif z in (2, 3):
                                        ct["played"].add(cid)
                            if is_t1:
                                ct["seen_t1"] = True
                    else:
                        opp_groups.setdefault(j["opp_model_key"], []).append((sid, obs))

                chosen_actions: dict[int, int] = {}

                def _record_played_opt(
                    sid: int, obs: dict[str, Any], a_idx: int, is_cand: bool
                ) -> None:
                    if is_cand and track_cards and sid in card_track:
                        opts_arr = obs["compact"]["options"]
                        if 0 <= a_idx < len(opts_arr) and opts_arr.shape[1] > 4:
                            opt_type = int(opts_arr[a_idx, 0])
                            opt_card_row = int(opts_arr[a_idx, 4])
                            if opt_type in (1, 5, 6) and 0 <= opt_card_row < len(
                                self.row_to_card_id
                            ):
                                card_track[sid]["played"].add(
                                    self.row_to_card_id[opt_card_row]
                                )

                def _pick_actions(
                    model: CompactScorerPyTorch,
                    meta: LoadedPackMeta,
                    items: list[tuple[int, dict[str, Any]]],
                    is_cand: bool,
                    out_actions: dict[int, int],
                ) -> None:
                    if not items:
                        return
                    multi_items: list[tuple[int, dict[str, Any]]] = []
                    for sid, obs in items:
                        if len(obs["compact"]["options"]) <= 1:
                            out_actions[sid] = 0
                            _record_played_opt(sid, obs, 0, is_cand)
                        else:
                            multi_items.append((sid, obs))
                    if not multi_items:
                        return
                    probs_list, _ = score_decisions_batch(
                        model,
                        meta,
                        [obs for _, obs in multi_items],
                        device=self.device,
                        chunk_size=self.batch_size,
                        use_amp=self.use_amp,
                    )
                    for (sid, obs), probs in zip(multi_items, probs_list):
                        if sample and len(probs) > 1:
                            p = probs.astype(np.float64)
                            p_sum = float(p.sum())
                            p = (
                                p / p_sum
                                if (np.isfinite(p_sum) and p_sum > 0.0)
                                else np.full((len(p),), 1.0 / len(p), dtype=np.float64)
                            )
                            a_idx = int(rng.choice(len(p), p=p))
                        else:
                            a_idx = int(np.argmax(probs))
                        out_actions[sid] = a_idx
                        _record_played_opt(sid, obs, a_idx, is_cand)

                _pick_actions(
                    cand_m, cand_meta, cand_group, is_cand=True, out_actions=chosen_actions
                )
                # Score already-resident specialists first to avoid LRU thrashing when
                # unique opponents exceed `max_gpu_specialists`.
                ordered_opp_keys = sorted(
                    opp_groups.keys(), key=lambda k: 0 if k in self._specialist_cache else 1
                )
                for opp_key in ordered_opp_keys:
                    items = opp_groups[opp_key]
                    om, ometa = self._get_specialist_with_pins(opp_key, pinned=pinned_keys)
                    _pick_actions(om, ometa, items, is_cand=False, out_actions=chosen_actions)

                active_obs.clear()
                step_results = self.env.step_fast(chosen_actions)
                finished_count = 0
                for res in step_results:
                    if "error" in res:
                        raise RuntimeError(f"Rust env step error: {res['error']}")
                    sid = res["id"]
                    if res["done"]:
                        _record_done(active_meta.pop(sid), res)
                        finished_count += 1
                    else:
                        active_obs[sid] = res

                if finished_count > 0:
                    if job_cursor < len(jobs):
                        _fill_slots()
                    _emit_games()
        finally:
            _emit_games(force=True)
            card_track.clear()
            if self.device.type == "cuda" and self._evicted_since_empty_cache:
                torch.cuda.empty_cache()
                self._evicted_since_empty_cache = False

        # Aggregate weighted win rates & SEs
        eval_results: list[EvalResult] = []
        for d_idx, deck in enumerate(decks):
            stats_list = list(matchup_maps[d_idx].values())
            active_stats = [s for s in stats_list if s.games > 0]
            w_sum = sum(
                s.weight
                for s in active_stats
                if math.isfinite(s.weight) and s.weight > 0.0
            )
            if w_sum > 0:
                w_wr = sum(
                    (s.weight / w_sum) * s.win_rate
                    for s in active_stats
                    if math.isfinite(s.weight) and s.weight > 0.0
                )
                w_var = sum(
                    ((s.weight / w_sum) ** 2) * (s.win_rate * (1.0 - s.win_rate) / max(1, s.games))
                    for s in active_stats
                    if math.isfinite(s.weight) and s.weight > 0.0
                )
                w_se = math.sqrt(max(0.0, w_var))
            else:
                w_wr = 0.0
                w_se = 0.0
            ci_lo = max(0.0, w_wr - 1.96 * w_se)
            ci_hi = min(1.0, w_wr + 1.96 * w_se)
            traces = (
                _select_balanced_traces(
                    deck, trace_wins[d_idx], trace_losses[d_idx], record_traces_count
                )
                if record_traces_count > 0
                else []
            )
            eval_results.append(
                EvalResult(
                    deck=deck,
                    weighted_wr=w_wr,
                    weighted_se=w_se,
                    ci95_low=ci_lo,
                    ci95_high=ci_hi,
                    total_games=sum(s.games for s in stats_list),
                    total_truncated=sum(s.truncated for s in stats_list),
                    per_matchup=stats_list,
                    per_game_outcomes=game_outcomes[d_idx],
                    card_stats=card_stats_list[d_idx],
                    traces=traces,
                )
            )
        return eval_results
