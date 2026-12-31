"""GPU-batched paired-seed evaluator with specialist opponent routing and card tracking."""

from __future__ import annotations

import datetime as dt
import math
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
    load_compact_pack,
    score_decisions_batch,
)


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
    weights = np.array([max(0.0, o.weight) for o in opponents], dtype=np.float64)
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
            order = np.argsort(-(raw - floors))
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
    if opp.cards:
        config[f"{opp_seat}CustomDeck"] = {
            "id": opp.id,
            "leader": opp.leader,
            "cards": dict(opp.cards),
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
    import json

    return "\n".join(json.dumps(line) for line in lines) + "\n"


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
        batch_size: int = 256,
        use_amp: bool | None = None,
    ) -> None:
        self.env = env
        self.catalog = catalog
        self.base_pack_path = Path(base_pack_path)
        self.adapters_dir = Path(adapters_dir)
        self.meta_opponents = list(meta_opponents)
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.use_amp = (device.type == "cuda") if use_amp is None else bool(use_amp)
        self.env_card_rows: dict[str, int] = env.assets()["cardRows"]
        self.row_to_card_id: list[str] = env.card_row_to_id()

        # Load base model once
        self.base_model, self.base_meta = load_compact_pack(
            self.base_pack_path,
            None,
            device=self.device,
            env_card_rows=self.env_card_rows,
        )
        self._specialist_cache: dict[str, tuple[CompactScorerPyTorch, LoadedPackMeta]] = {}

    def adapter_path_for(self, leader_id: str) -> Path | None:
        p = self.adapters_dir / f"scorer-adapter-{leader_id.lower()}.json"
        return p if p.is_file() else None

    def get_specialist(self, leader_id: str) -> tuple[CompactScorerPyTorch, LoadedPackMeta]:
        key = leader_id.upper()
        if key not in self._specialist_cache:
            ad = self.adapter_path_for(key)
            if ad is not None:
                self._specialist_cache[key] = load_compact_pack(
                    self.base_pack_path,
                    ad,
                    device=self.device,
                    env_card_rows=self.env_card_rows,
                )
            else:
                self._specialist_cache[key] = (self.base_model, self.base_meta)
        return self._specialist_cache[key]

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
    ) -> list[EvalResult]:
        """Evaluate multiple candidate decks concurrently in one shared GPU batch loop."""
        if not decks:
            return []

        opps = opponents if opponents is not None else self.meta_opponents
        if seed_map is None:
            seed_map = allocate_seeds_by_weight(opps, total_seeds, seed_prefix)

        if candidate_model is None or candidate_meta is None:
            cand_m, cand_meta = self.get_specialist(decks[0].leader)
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
        traces_list: list[list[CapturedTrace]] = [[] for _ in decks]

        # Build job queue
        jobs: list[dict[str, Any]] = []
        next_slot_id = 1
        for d_idx, deck in enumerate(decks):
            cand_asset = deck.to_deck_asset(seed_key=deck.leader)
            cand_id = deck.short_id()
            for opp in opps:
                opp_asset = (
                    Deck(leader=opp.leader, cards=opp.cards).to_deck_asset(seed_key=f"opp-{opp.id}")
                    if opp.cards
                    else None
                )
                opp_model_key = opp.leader.upper()
                seeds = seed_map.get(opp.id, [])
                for s_idx, seed in enumerate(seeds):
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

        # Ensure all needed opponent specialist models are loaded
        for opp_key in {j["opp_model_key"] for j in jobs}:
            self.get_specialist(opp_key)

        rng = np.random.default_rng(rng_seed)
        job_cursor = 0
        active_meta: dict[int, dict[str, Any]] = {}
        active_obs: dict[int, dict[str, Any]] = {}
        card_track: dict[int, dict[str, Any]] = {}

        def _register_card_track(slot_id: int) -> None:
            if track_cards:
                card_track[slot_id] = {
                    "seen_t1": False,
                    "opening": set(),
                    "drawn": set(),
                    "played": set(),
                }

        def _record_done(job: dict[str, Any], res: dict[str, Any]) -> None:
            d_idx = job["d_idx"]
            opp: MetaOpponent = job["opp"]
            cand_seat = job["cand_seat"]
            ms = matchup_maps[d_idx][opp.id]
            if res.get("truncated") or res.get("winner") not in ("p1", "p2"):
                ms.truncated += 1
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
                t_list = traces_list[d_idx]
                # Collect balanced wins & losses across opponents
                if len(t_list) < record_traces_count:
                    want_win = len(t_list) % 2 == 0
                    need_any = len(t_list) >= record_traces_count // 2
                    if need_any or won == want_win:
                        outcome_tag = "win" if won else "loss"
                        fname = f"{decks[d_idx].leader}_{opp.leader}_{cand_seat}_{outcome_tag}_{job['slot_id']}.jsonl"
                        t_list.append(
                            CapturedTrace(
                                filename=fname,
                                opponent_id=opp.id,
                                opponent_name=opp.name,
                                cand_seat=cand_seat,
                                won=won,
                                turns=int(res.get("turn", 0)),
                                jsonl_text=format_replay_jsonl(
                                    cand_deck=decks[d_idx],
                                    opp=opp,
                                    cand_seat=cand_seat,
                                    seed=job["seed"],
                                    winner=res["winner"],
                                    raw_trace=res["trace"],
                                ),
                            )
                        )

        # Prime initial batch
        init_batch = jobs[: self.batch_size]
        job_cursor = len(init_batch)
        for j in init_batch:
            active_meta[j["slot_id"]] = j
            _register_card_track(j["slot_id"])
        for res in self.env.reset([j["spec"] for j in init_batch]):
            if "error" in res:
                raise RuntimeError(f"Rust env reset error: {res['error']}")
            sid = res["id"]
            if res["done"]:
                _record_done(active_meta.pop(sid), res)
            else:
                active_obs[sid] = res

        # Top-up helper for games that finish immediately on reset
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

            def _pick_actions(
                model: CompactScorerPyTorch,
                meta: LoadedPackMeta,
                items: list[tuple[int, dict[str, Any]]],
                is_cand: bool,
                out_actions: dict[int, int],
            ) -> None:
                if not items:
                    return
                probs_list, _ = score_decisions_batch(
                    model,
                    meta,
                    [obs for _, obs in items],
                    device=self.device,
                    chunk_size=self.batch_size,
                    use_amp=self.use_amp,
                )
                for (sid, obs), probs in zip(items, probs_list):
                    if sample and len(probs) > 1:
                        p = probs.astype(np.float64)
                        p = p / p.sum() if p.sum() > 0 else np.full_like(p, 1.0 / len(p))
                        a_idx = int(rng.choice(len(p), p=p))
                    else:
                        a_idx = int(np.argmax(probs))
                    out_actions[sid] = a_idx
                    if is_cand and track_cards and sid in card_track:
                        opts_arr = obs["compact"]["options"]
                        if 0 <= a_idx < len(opts_arr):
                            opt_type = int(opts_arr[a_idx, 0])
                            opt_card_row = int(opts_arr[a_idx, 4])
                            if opt_type in (1, 5, 6) and 0 <= opt_card_row < len(self.row_to_card_id):
                                card_track[sid]["played"].add(self.row_to_card_id[opt_card_row])

            _pick_actions(cand_m, cand_meta, cand_group, is_cand=True, out_actions=chosen_actions)
            for opp_key, items in opp_groups.items():
                om, ometa = self.get_specialist(opp_key)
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

            if finished_count > 0 and job_cursor < len(jobs):
                repl = jobs[job_cursor : job_cursor + finished_count]
                job_cursor += len(repl)
                for j in repl:
                    active_meta[j["slot_id"]] = j
                    _register_card_track(j["slot_id"])
                for res in self.env.reset([j["spec"] for j in repl]):
                    if "error" in res:
                        raise RuntimeError(f"Rust env reset error: {res['error']}")
                    sid = res["id"]
                    if res["done"]:
                        _record_done(active_meta.pop(sid), res)
                    else:
                        active_obs[sid] = res

        # Aggregate weighted win rates & SEs
        eval_results: list[EvalResult] = []
        for d_idx, deck in enumerate(decks):
            stats_list = list(matchup_maps[d_idx].values())
            active_stats = [s for s in stats_list if s.games > 0]
            w_sum = sum(s.weight for s in active_stats)
            if w_sum > 0:
                w_wr = sum((s.weight / w_sum) * s.win_rate for s in active_stats)
                w_var = sum(
                    ((s.weight / w_sum) ** 2) * (s.win_rate * (1.0 - s.win_rate) / max(1, s.games))
                    for s in active_stats
                )
                w_se = math.sqrt(max(0.0, w_var))
            else:
                w_wr = 0.0
                w_se = 0.0
            ci_lo = max(0.0, w_wr - 1.96 * w_se)
            ci_hi = min(1.0, w_wr + 1.96 * w_se)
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
                    traces=traces_list[d_idx],
                )
            )
        return eval_results
