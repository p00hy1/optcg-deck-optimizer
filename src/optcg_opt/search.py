"""Hybrid Full-Open deck optimizer: single-card screening, paired-seed GA with Successive Halving, and >2 SE greedy polish."""

from __future__ import annotations

import ast
import json
import math
import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .advanced_search import (
    compute_objective_score,
    map_elites_select,
    synergy_package_mutate,
)
from .analysis import paired_difference
from .evaluator import EvalResult, PairedEvaluator
from .legality import CardInfo, Deck, DeckValidator
from .live_progress import serialize_matchups
from .model import CompactScorerPyTorch, LoadedPackMeta

_VALID_SEARCH_MODES = ("hybrid_bandit", "classic")
_VALID_OBJECTIVES = ("weighted", "minimax_blend", "robust_core")
_GENERIC_TRAITS = frozenset({"", "?", "-", "n/a", "none", "unknown"})
_SYNERGY_MUTATION_PROB = 0.35


def _normalize_search_mode(search_mode: str) -> str:
    mode = search_mode.strip().lower()
    if mode not in _VALID_SEARCH_MODES:
        raise ValueError(
            f"Unknown search_mode {search_mode!r}; expected 'hybrid_bandit' or 'classic'."
        )
    return mode


def _mutate_for_mode(
    deck: Deck,
    validator: DeckValidator,
    rng: random.Random,
    pool: list[CardInfo],
    card_weights: dict[str, float],
    search_mode: str,
) -> Deck:
    if search_mode == "hybrid_bandit" and rng.random() < _SYNERGY_MUTATION_PROB:
        return synergy_package_mutate(deck, validator, rng, pool, card_weights)
    return mutate_deck(deck, validator, rng, pool, card_weights)


def _min_matchup_wr(
    res: EvalResult, *, exclude_mirrors: bool = False
) -> tuple[float | None, str | None]:
    if exclude_mirrors:
        non_mirror = [
            (m.win_rate, m.opponent_id)
            for m in res.per_matchup
            if m.games > 0 and not m.is_mirror
        ]
        played = non_mirror or [
            (m.win_rate, m.opponent_id) for m in res.per_matchup if m.games > 0
        ]
    else:
        played = [(m.win_rate, m.opponent_id) for m in res.per_matchup if m.games > 0]
    if not played:
        return None, None
    wr, opp_id = min(played, key=lambda pair: (pair[0], pair[1]))
    return float(wr), opp_id


def sanitize_json_value(obj: Any) -> Any:
    """Recursively convert NaN/Infinity floats to None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(sanitize_json_value(v) for v in obj)
    return obj


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    clean = sanitize_json_value(payload)
    tmp.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _deck_from_dict(data: dict[str, Any]) -> Deck:
    return Deck(leader=str(data["leader"]), cards={k: int(v) for k, v in data["cards"].items()})


def _deck_to_dict(deck: Deck) -> dict[str, Any]:
    return {"leader": deck.leader, "cards": dict(deck.cards)}


def _card_sampling_weights(card_scores: dict[str, float], pool: list[CardInfo]) -> dict[str, float]:
    """Convert marginal screening ΔWR scores into smooth positive sampling weights."""
    if not card_scores:
        return {c.card_number: 1.0 for c in pool}
    vals = list(card_scores.values())
    lo = min(vals)
    hi = max(vals)
    span = max(hi - lo, 1e-4)
    out: dict[str, float] = {}
    for c in pool:
        s = card_scores.get(c.card_number, (lo + hi) * 0.5)
        norm = (s - lo) / span
        # Keep non-zero floor (0.15) so no card is ever permanently excluded
        out[c.card_number] = 0.15 + 1.85 * (norm ** 1.5)
    return out


def _inject_card_for_screening(
    anchor: Deck,
    card: CardInfo,
    validator: DeckValidator,
    rng: random.Random,
    pool: list[CardInfo],
) -> Deck | None:
    """Create a strictly legal 50-card probe deck containing `card` to measure its marginal ΔWR."""
    if card.card_number in validator.constraints.banned_cards:
        return None
    locked = validator.constraints.locked_cards
    target_qty = min(max(locked.get(card.card_number, 0), min(4, card.copy_limit)), card.copy_limit)
    if anchor.cards.get(card.card_number, 0) >= target_qty:
        # Card is already maxed in anchor: test removing it to measure contribution
        counts = dict(anchor.cards)
        drop_to = locked.get(card.card_number, 0)
        if counts.get(card.card_number, 0) <= drop_to:
            return None
        if drop_to <= 0:
            counts.pop(card.card_number, None)
        else:
            counts[card.card_number] = drop_to
        fill_pool = [c for c in pool if c.card_number != card.card_number]
        try:
            probe = validator.repair(anchor.leader, counts, rng, pool=fill_pool)
        except RuntimeError:
            try:
                probe = validator.repair(anchor.leader, counts, rng, pool=pool)
            except RuntimeError:
                return None
        return None if probe.fingerprint() == anchor.fingerprint() else probe

    partners = validator.banned_partner_map().get(card.card_number, set())
    if anchor.leader in partners or any(p in locked for p in partners):
        return None

    counts = {k: v for k, v in anchor.cards.items() if k not in partners}
    counts[card.card_number] = target_qty

    # Drop `need` unlocked cards deterministically from the lowest-count non-locked slots
    reducible = [
        k for k in sorted(counts.keys())
        if k != card.card_number and counts[k] > locked.get(k, 0)
    ]
    rng.shuffle(reducible)
    while sum(counts.values()) > 50 and reducible:
        pick = reducible[0]
        counts[pick] -= 1
        if counts[pick] <= locked.get(pick, 0):
            reducible.pop(0)
        if counts[pick] <= 0:
            del counts[pick]
    try:
        probe = validator.repair(anchor.leader, counts, rng, pool=pool)
    except RuntimeError:
        return None
    return None if probe.fingerprint() == anchor.fingerprint() else probe


def screen_full_pool(
    leader_id: str,
    evaluator: PairedEvaluator,
    validator: DeckValidator,
    *,
    screen_seeds: int,
    seed_prefix: str,
    rng_seed: int = 42,
    candidate_model: CompactScorerPyTorch | None = None,
    candidate_meta: LoadedPackMeta | None = None,
    max_cards: int | None = None,
    chunk_size: int = 24,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, float], list[str], Deck]:
    """Phase 1: screen the full Standard-legal color pool for marginal card value."""
    rng = random.Random(rng_seed)
    pool = validator.legal_pool(leader_id)
    if not pool:
        raise ValueError(f"Legal card pool for {leader_id} is empty.")

    # Prefer a valid community list as the anchor; otherwise sample a random legal build.
    human = validator.catalog.default_community_deck(leader_id)
    if human is not None and not validator.validate(human):
        anchor = human
    else:
        anchor = validator.sample_random_deck(leader_id, rng, pool=pool)

    # Probe every legal card (optional cap only for ultra-fast unit tests)
    cards_to_probe = list(pool)
    if max_cards is not None and len(cards_to_probe) > max_cards:
        # Always include anchor cards + random sample of the rest
        anchor_set = set(anchor.cards.keys())
        in_anchor = [c for c in cards_to_probe if c.card_number in anchor_set]
        rest = [c for c in cards_to_probe if c.card_number not in anchor_set]
        rng.shuffle(rest)
        cards_to_probe = (in_anchor + rest)[:max_cards]

    # Measure anchor baseline on shared screening seeds
    anchor_res = evaluator.evaluate(
        anchor,
        screen_seeds,
        seed_prefix,
        candidate_model=candidate_model,
        candidate_meta=candidate_meta,
    )

    probes: list[tuple[CardInfo, Deck, bool]] = []
    for card in cards_to_probe:
        already_maxed = anchor.cards.get(card.card_number, 0) >= min(4, card.copy_limit)
        probe = _inject_card_for_screening(anchor, card, validator, rng, pool)
        if probe is not None:
            probes.append((card, probe, already_maxed))

    planned_games_total = (1 + len(probes)) * screen_seeds * 2
    if on_progress is not None:
        on_progress(
            {
                "round": 1,
                "rounds": 1,
                "cards_done": 0,
                "cards_total": len(probes),
                "round_seeds": screen_seeds,
                "top_card": None,
                "top_delta": 0.0,
                "planned_games_total": planned_games_total,
            }
        )

    scores: dict[str, float] = {c.card_number: 0.0 for c in pool}
    probed_ids: set[str] = set()
    for start in range(0, len(probes), chunk_size):
        chunk = probes[start : start + chunk_size]
        res_list = evaluator.evaluate_many(
            [p[1] for p in chunk],
            screen_seeds,
            seed_prefix,
            candidate_model=candidate_model,
            candidate_meta=candidate_meta,
        )
        for (card, _, already_maxed), res in zip(chunk, res_list):
            diff = paired_difference(res.per_game_outcomes, anchor_res.per_game_outcomes)
            # If probe removed a maxed anchor card, negate delta so positive always means "card helps"
            scores[card.card_number] = -diff.delta if already_maxed else diff.delta
            probed_ids.add(card.card_number)

        cards_done = min(len(probes), start + len(chunk))
        best_cid, best_delta = max(
            ((cid, scores[cid]) for cid in probed_ids),
            key=lambda kv: (kv[1], kv[0]),
        )
        print(
            f"[stage1-screen] cards {cards_done}/{len(probes)} · best={best_cid} ({best_delta:+.3f})",
            flush=True,
        )
        if on_progress is not None:
            on_progress(
                {
                    "round": 1,
                    "rounds": 1,
                    "cards_done": cards_done,
                    "cards_total": len(probes),
                    "round_seeds": screen_seeds,
                    "top_card": best_cid,
                    "top_delta": best_delta,
                    "planned_games_total": planned_games_total,
                }
            )

    ranked = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
    return scores, ranked, anchor


def crossover_decks(
    parent_a: Deck,
    parent_b: Deck,
    validator: DeckValidator,
    rng: random.Random,
    pool: list[CardInfo],
    card_weights: dict[str, float],
) -> Deck:
    """Merge two parent decks into a strictly legal 50-card child deck."""
    all_ids = set(parent_a.cards.keys()) | set(parent_b.cards.keys())
    raw: dict[str, int] = {}
    for cn in sorted(all_ids):
        qa = parent_a.cards.get(cn, 0)
        qb = parent_b.cards.get(cn, 0)
        mode = rng.random()
        if mode < 0.4:
            q = qa
        elif mode < 0.8:
            q = qb
        else:
            q = (qa + qb + rng.randint(0, 1)) // 2
        if q > 0:
            raw[cn] = q
    return validator.repair(parent_a.leader, raw, rng, pool=pool, card_weights=card_weights)


def mutate_deck(
    deck: Deck,
    validator: DeckValidator,
    rng: random.Random,
    pool: list[CardInfo],
    card_weights: dict[str, float],
) -> Deck:
    """Apply legal-preserving deck mutations (copy shifts, prior swaps, uniform exploration)."""
    counts = dict(deck.cards)
    locked = validator.constraints.locked_cards
    pool_map = {c.card_number: c for c in pool}
    partners = validator.banned_partner_map()
    n_ops = rng.choices([1, 2, 3], weights=[0.5, 0.35, 0.15], k=1)[0]

    for _ in range(n_ops):
        op = rng.random()
        reducible = [cn for cn, q in counts.items() if q > locked.get(cn, 0)]
        if not reducible:
            break

        if op < 0.35:
            # Copy-count shift +/-1 between two in-deck cards
            drop_id = rng.choice(reducible)
            add_candidates = [
                cn
                for cn in counts
                if cn != drop_id and cn in pool_map and counts[cn] < pool_map[cn].copy_limit
            ]
            if add_candidates:
                add_id = rng.choice(add_candidates)
                counts[drop_id] -= 1
                if counts[drop_id] <= 0:
                    del counts[drop_id]
                counts[add_id] = counts.get(add_id, 0) + 1
        elif op < 0.80:
            # Prior-guided swap (1-3 copies) from full legal pool
            drop_id = rng.choice(reducible)
            ws = [max(0.05, card_weights.get(c.card_number, 0.5)) for c in pool]
            cand = rng.choices(pool, weights=ws, k=1)[0]
            if cand.card_number == drop_id:
                continue
            blocked = partners.get(cand.card_number, set())
            if deck.leader in blocked or any(counts.get(p, 0) > 0 for p in blocked if p != drop_id):
                continue
            max_move = min(
                counts[drop_id] - locked.get(drop_id, 0),
                cand.copy_limit - counts.get(cand.card_number, 0),
                rng.randint(1, 3),
            )
            if max_move <= 0:
                continue
            counts[drop_id] -= max_move
            if counts[drop_id] <= 0:
                del counts[drop_id]
            counts[cand.card_number] = counts.get(cand.card_number, 0) + max_move
        else:
            # Pure uniform exploration across the ENTIRE legal pool
            drop_id = rng.choice(reducible)
            cand = rng.choice(pool)
            if cand.card_number == drop_id:
                continue
            blocked = partners.get(cand.card_number, set())
            if deck.leader in blocked or any(counts.get(p, 0) > 0 for p in blocked if p != drop_id):
                continue
            max_move = min(
                counts[drop_id] - locked.get(drop_id, 0),
                cand.copy_limit - counts.get(cand.card_number, 0),
                rng.randint(1, 4),
            )
            if max_move <= 0:
                continue
            counts[drop_id] -= max_move
            if counts[drop_id] <= 0:
                del counts[drop_id]
            counts[cand.card_number] = counts.get(cand.card_number, 0) + max_move

    return validator.repair(deck.leader, counts, rng, pool=pool, card_weights=card_weights)


def build_initial_population(
    leader_id: str,
    population_size: int,
    validator: DeckValidator,
    card_scores: dict[str, float],
    rng: random.Random,
    seed_decks: list[Deck] | None = None,
) -> list[Deck]:
    """Assemble a diverse legal initial population mixing seeds, screened builds, and random builds."""
    pool = validator.legal_pool(leader_id)
    weights = _card_sampling_weights(card_scores, pool)
    seen: set[str] = set()
    pop: list[Deck] = []

    def _add(d: Deck) -> None:
        fp = d.fingerprint()
        if fp not in seen and not validator.validate(d):
            seen.add(fp)
            pop.append(d)

    # 1. Include any provided elite/seed decks
    for d in seed_decks or []:
        if len(pop) >= population_size:
            break
        _add(d)

    # 2. Include valid community lists for this Leader (if any)
    for d in validator.catalog.community_decks(leader_id):
        if len(pop) >= max(1, population_size // 2):
            break
        if not validator.validate(d):
            _add(d)

    # 3. Include ~25% purely random legal decks (zero prior bias)
    random_quota = max(1, population_size // 4)
    for _ in range(random_quota * 3):
        if len([d for d in pop]) >= population_size or random_quota <= 0:
            break
        d = validator.sample_random_deck(leader_id, rng, pool=pool, card_weights=None)
        if d.fingerprint() not in seen:
            _add(d)
            random_quota -= 1

    # 4. Fill remaining slots with prior-weighted decks + mutations of existing seeds
    attempts = 0
    while len(pop) < population_size and attempts < population_size * 10:
        attempts += 1
        if pop and rng.random() < 0.45:
            parent = rng.choice(pop)
            _add(mutate_deck(parent, validator, rng, pool, weights))
        else:
            _add(validator.sample_random_deck(leader_id, rng, pool=pool, card_weights=weights))

    # Fallback pad if strict uniqueness couldn't fill tiny pools
    while len(pop) < population_size:
        pop.append(validator.sample_random_deck(leader_id, rng, pool=pool, card_weights=weights))
    return pop[:population_size]


def _tournament_select(
    ranked: list[tuple[Deck, EvalResult]],
    rng: random.Random,
    k: int = 3,
    *,
    objective: str = "weighted",
    minimax_alpha: float = 0.25,
    cvar_k: int = 3,
    consistency_penalty: float = 0.015,
) -> Deck:
    sample = rng.sample(ranked, k=min(k, len(ranked)))
    sample.sort(
        key=lambda item: compute_objective_score(
            item[1],
            objective=objective,
            minimax_alpha=minimax_alpha,
            cvar_k=cvar_k,
            consistency_penalty=consistency_penalty,
        ),
        reverse=True,
    )
    return sample[0][0]


def run_ga_search(
    *,
    stage_name: str,
    leader_id: str,
    evaluator: PairedEvaluator,
    validator: DeckValidator,
    card_scores: dict[str, float],
    population_size: int,
    elites: int,
    generations: int,
    halving_seeds: list[int],
    seed_prefix: str,
    rng_seed: int,
    initial_decks: list[Deck] | None = None,
    candidate_model: CompactScorerPyTorch | None = None,
    candidate_meta: LoadedPackMeta | None = None,
    resume_state: dict[str, Any] | None = None,
    on_checkpoint: Callable[[dict[str, Any]], None] | None = None,
    search_mode: str = "hybrid_bandit",
    objective: str = "weighted",
    minimax_alpha: float = 0.25,
    cvar_k: int = 3,
    consistency_penalty: float = 0.015,
    on_halving_round: Callable[[int, int, int, int, int], None] | None = None,
    on_gen_complete: Callable[[int, Deck, EvalResult, float, Deck, EvalResult | None], None] | None = None,
) -> dict[str, Any]:
    """Run paired-seed evolutionary search with Successive Halving and generation checkpoints."""
    mode = _normalize_search_mode(search_mode)
    obj = objective.strip().lower()
    if obj not in _VALID_OBJECTIVES:
        raise ValueError(
            f"Unknown objective {objective!r}; expected 'weighted', 'minimax_blend', or 'robust_core'."
        )

    pool = validator.legal_pool(leader_id)
    weights = _card_sampling_weights(card_scores, pool)
    rng = random.Random(rng_seed)

    if resume_state is not None:
        start_gen = int(resume_state["completed_generations"])
        population = [_deck_from_dict(d) for d in resume_state["population"]]
        history: list[dict[str, Any]] = list(resume_state["history"])
        if "rng_state" in resume_state:
            rng.setstate(ast.literal_eval(resume_state["rng_state"]))
        # Restore best decks cleanly
        best_deck = _deck_from_dict(resume_state["best_deck"])
        best_wr = float(resume_state["best_wr"])
        best_score = float(resume_state.get("best_score", best_wr))
        elite_decks = [_deck_from_dict(d) for d in resume_state.get("elites", [])]
    else:
        start_gen = 0
        population = build_initial_population(
            leader_id, population_size, validator, card_scores, rng, seed_decks=initial_decks
        )
        history = []
        best_deck = population[0]
        best_wr = -1.0
        best_score = -1.0
        elite_decks = list(population[:elites])
    best_result: EvalResult | None = None
    best_per_matchup: list[dict[str, Any]] | None = (
        list(resume_state["best_per_matchup"])
        if resume_state is not None and isinstance(resume_state.get("best_per_matchup"), list)
        else None
    )

    stages = [max(1, int(s)) for s in halving_seeds]
    if not stages:
        stages = [4]

    for gen in range(start_gen, generations):
        gen_prefix = f"{seed_prefix}-g{gen}"
        survivors = list(population)
        last_results: list[tuple[Deck, EvalResult]] = []

        for s_idx, n_seeds in enumerate(stages):
            if on_halving_round is not None:
                on_halving_round(gen, s_idx, len(stages), len(survivors), n_seeds)
            res_list = evaluator.evaluate_many(
                survivors,
                n_seeds,
                gen_prefix,
                candidate_model=candidate_model,
                candidate_meta=candidate_meta,
            )
            ranked = sorted(
                zip(survivors, res_list),
                key=lambda item: (
                    compute_objective_score(
                        item[1],
                        objective=obj,
                        minimax_alpha=minimax_alpha,
                        cvar_k=cvar_k,
                        consistency_penalty=consistency_penalty,
                    ),
                    -max(
                        item[1].weighted_se,
                        0.5 / math.sqrt(max(item[1].total_games, 1)),
                    ),
                ),
                reverse=True,
            )
            last_results = ranked
            if s_idx < len(stages) - 1:
                keep_cap = max(elites, (len(ranked) + 1) // 2)
                top_res = ranked[0][1]
                top_score = compute_objective_score(
                    top_res,
                    objective=obj,
                    minimax_alpha=minimax_alpha,
                    cvar_k=cvar_k,
                    consistency_penalty=consistency_penalty,
                )
                kept_decks = [d for d, _ in ranked[:elites]]
                for d, res in ranked[elites:keep_cap]:
                    cand_score = compute_objective_score(
                        res,
                        objective=obj,
                        minimax_alpha=minimax_alpha,
                        cvar_k=cvar_k,
                        consistency_penalty=consistency_penalty,
                    )
                    diff = paired_difference(top_res.per_game_outcomes, res.per_game_outcomes)
                    if diff.n_pairs >= 4 and diff.se > 0.0:
                        if diff.delta > 2.5 * diff.se:
                            continue
                    else:
                        top_se = max(
                            top_res.weighted_se,
                            0.5 / math.sqrt(max(top_res.total_games, 1)),
                        )
                        res_se = max(
                            res.weighted_se,
                            0.5 / math.sqrt(max(res.total_games, 1)),
                        )
                        if (top_score - cand_score) > 2.5 * math.hypot(top_se, res_se):
                            continue
                    kept_decks.append(d)
                survivors = kept_decks

        gen_best_deck, gen_best_res = last_results[0]
        gen_best_score = compute_objective_score(
            gen_best_res,
            objective=obj,
            minimax_alpha=minimax_alpha,
            cvar_k=cvar_k,
            consistency_penalty=consistency_penalty,
        )
        gen_min_wr, _ = _min_matchup_wr(gen_best_res, exclude_mirrors=(obj == "robust_core"))
        mean_wr = sum(r.weighted_wr for _, r in last_results) / max(1, len(last_results))
        uniq_cards = len({cid for d in population for cid in d.cards})
        avg_copies: dict[str, float] = {}
        for d, _ in last_results[: max(elites, len(last_results))]:
            for cid, qty in d.cards.items():
                avg_copies[cid] = avg_copies.get(cid, 0.0) + qty
        denom = float(max(1, len(last_results)))
        avg_copies = {k: v / denom for k, v in avg_copies.items()}

        if gen_best_score >= best_score:
            best_score = gen_best_score
            best_wr = gen_best_res.weighted_wr
            best_deck = gen_best_deck.copy()
            best_result = gen_best_res
            best_per_matchup = serialize_matchups(gen_best_res.per_matchup)

        if mode == "hybrid_bandit":
            elite_decks = [
                d.copy()
                for d in map_elites_select(
                    last_results,
                    validator.catalog,
                    elites,
                    objective=obj,
                    minimax_alpha=minimax_alpha,
                    cvar_k=cvar_k,
                    consistency_penalty=consistency_penalty,
                )
            ]
        else:
            elite_decks = [d.copy() for d, _ in last_results[:elites]]

        history.append(
            {
                "stage": stage_name,
                "gen": gen,
                "best_wr": gen_best_res.weighted_wr,
                "best_score": gen_best_score,
                "best_se": gen_best_res.weighted_se,
                "mean_wr": mean_wr,
                "min_matchup_wr": gen_min_wr,
                "unique_cards_in_pop": uniq_cards,
                "best_deck_id": gen_best_deck.short_id(),
                "best_deck_cards": dict(gen_best_deck.cards),
                "avg_copies": avg_copies,
                "seeds_final_round": stages[-1],
            }
        )
        print(
            f"[{stage_name}] gen {gen + 1}/{generations}: best={gen_best_res.weighted_wr:.3f} "
            f"(±{gen_best_res.weighted_se:.3f}, score={gen_best_score:.3f}, mode={mode}) "
            f"mean={mean_wr:.3f} uniq_cards={uniq_cards}",
            flush=True,
        )
        if on_gen_complete is not None:
            on_gen_complete(gen, gen_best_deck, gen_best_res, gen_best_score, best_deck, best_result)

        # Build next generation
        next_pop: list[Deck] = [d.copy() for d in elite_decks]
        seen = {d.fingerprint() for d in next_pop}
        attempts = 0
        while len(next_pop) < population_size and attempts < population_size * 12:
            attempts += 1
            if len(last_results) >= 2 and rng.random() < 0.55:
                p1 = _tournament_select(
                    last_results,
                    rng,
                    objective=obj,
                    minimax_alpha=minimax_alpha,
                    cvar_k=cvar_k,
                    consistency_penalty=consistency_penalty,
                )
                p2 = _tournament_select(
                    last_results,
                    rng,
                    objective=obj,
                    minimax_alpha=minimax_alpha,
                    cvar_k=cvar_k,
                    consistency_penalty=consistency_penalty,
                )
                child = crossover_decks(p1, p2, validator, rng, pool, weights)
                if rng.random() < 0.65:
                    child = _mutate_for_mode(child, validator, rng, pool, weights, mode)
            elif rng.random() < 0.12:
                # Fresh random injection keeps diversity alive
                child = validator.sample_random_deck(leader_id, rng, pool=pool, card_weights=None)
            else:
                parent = _tournament_select(
                    last_results,
                    rng,
                    objective=obj,
                    minimax_alpha=minimax_alpha,
                    cvar_k=cvar_k,
                    consistency_penalty=consistency_penalty,
                )
                child = _mutate_for_mode(parent, validator, rng, pool, weights, mode)
            fp = child.fingerprint()
            if fp not in seen:
                seen.add(fp)
                next_pop.append(child)
        while len(next_pop) < population_size:
            if elite_decks:
                next_pop.append(
                    _mutate_for_mode(elite_decks[0], validator, rng, pool, weights, mode)
                )
            else:
                next_pop.append(
                    validator.sample_random_deck(leader_id, rng, pool=pool, card_weights=weights)
                )
        population = next_pop

        state = {
            "stage": stage_name,
            "completed_generations": gen + 1,
            "population": [_deck_to_dict(d) for d in population],
            "elites": [_deck_to_dict(d) for d in elite_decks],
            "best_deck": _deck_to_dict(best_deck),
            "best_wr": best_wr,
            "best_score": best_score,
            "best_per_matchup": best_per_matchup,
            "objective": obj,
            "search_mode": mode,
            "history": history,
            "rng_state": repr(rng.getstate()),
        }
        if on_checkpoint is not None:
            on_checkpoint(state)

    final_state = {
        "stage": stage_name,
        "completed_generations": generations,
        "population": [_deck_to_dict(d) for d in population],
        "elites": [_deck_to_dict(d) for d in elite_decks],
        "best_deck": _deck_to_dict(best_deck),
        "best_wr": best_wr,
        "best_score": best_score,
        "best_per_matchup": best_per_matchup,
        "objective": obj,
        "search_mode": mode,
        "history": history,
    }
    return final_state


def _build_polish_bench(
    deck: Deck,
    ranked_pool: list[str],
    validator: DeckValidator,
    legal_pool: list[CardInfo],
) -> list[str]:
    """Select up to 32 polish candidates: top 24 ranked + up to 8 trait-matched legal cards."""
    bench: list[str] = []
    bench_set: set[str] = set()
    for cid in ranked_pool:
        if cid in deck.cards or cid in bench_set:
            continue
        bench.append(cid)
        bench_set.add(cid)
        if len(bench) >= 24:
            break

    active_traits: set[str] = set()
    leader_info = validator.catalog.get_card(deck.leader)
    if leader_info is not None:
        for t in leader_info.types:
            t_clean = t.strip()
            if len(t_clean) > 1 and t_clean.lower() not in _GENERIC_TRAITS:
                active_traits.add(t_clean)
    for cid in deck.cards:
        info = validator.catalog.get_card(cid)
        if info is None:
            continue
        for t in info.types:
            t_clean = t.strip()
            if len(t_clean) > 1 and t_clean.lower() not in _GENERIC_TRAITS:
                active_traits.add(t_clean)

    if active_traits:
        rank_pos = {cid: idx for idx, cid in enumerate(ranked_pool)}
        trait_cands = [
            c.card_number
            for c in legal_pool
            if c.card_number not in deck.cards
            and c.card_number not in bench_set
            and any(t.strip() in active_traits for t in c.types)
        ]
        trait_cands.sort(key=lambda cid: (rank_pos.get(cid, len(rank_pos)), cid))
        for cid in trait_cands[:8]:
            bench.append(cid)
            bench_set.add(cid)
    return bench


def run_coordinate_polish(
    *,
    start_deck: Deck,
    evaluator: PairedEvaluator,
    validator: DeckValidator,
    ranked_pool: list[str],
    max_steps: int,
    polish_seeds: int,
    seed_prefix: str,
    candidate_model: CompactScorerPyTorch | None = None,
    candidate_meta: LoadedPackMeta | None = None,
    z_threshold: float = 2.0,
    max_neighbors_per_step: int = 36,
    rng_seed: int = 99,
    search_mode: str = "hybrid_bandit",
    objective: str = "weighted",
    minimax_alpha: float = 0.25,
    cvar_k: int = 3,
    consistency_penalty: float = 0.015,
    on_step_complete: Callable[[int, Deck, EvalResult, dict[str, Any]], None] | None = None,
) -> tuple[Deck, list[dict[str, Any]]]:
    """Phase 3: greedy +1/-1 copy polish adopting changes under paired statistical gates."""
    _normalize_search_mode(search_mode)
    obj = objective.strip().lower()
    if obj not in _VALID_OBJECTIVES:
        raise ValueError(
            f"Unknown objective {objective!r}; expected 'weighted', 'minimax_blend', or 'robust_core'."
        )

    rng = random.Random(rng_seed)
    current = start_deck.copy()
    locked = validator.constraints.locked_cards
    partners = validator.banned_partner_map()
    legal_pool = validator.legal_pool(start_deck.leader)
    bench = _build_polish_bench(current, ranked_pool, validator, legal_pool)
    log: list[dict[str, Any]] = []

    min_c = validator.constraints.min_copies_per_card or 1
    max_uniq = validator.constraints.max_unique_cards
    exclude_mirrors = obj == "robust_core"

    def _eff_min(cn: str) -> int:
        info = validator.catalog.get_card(cn)
        return min(min_c, info.copy_limit) if info is not None else min_c

    def _validate_candidate(
        counts: dict[str, int], seen_fp: set[str]
    ) -> Deck | None:
        if sum(counts.values()) != 50:
            return None
        cand = Deck(leader=current.leader, cards=counts)
        fp = cand.fingerprint()
        if fp in seen_fp or validator.validate(cand):
            return None
        seen_fp.add(fp)
        return cand

    for step in range(max_steps):
        reducible = [cid for cid, q in current.cards.items() if q > locked.get(cid, 0)]
        if not reducible:
            break
        add_targets = [
            cid
            for cid in list(current.cards.keys()) + bench
            if (info := validator.catalog.get_card(cid)) is not None
            and current.cards.get(cid, 0) < info.copy_limit
            and current.leader not in partners.get(cid, set())
        ]
        # Build unique legal neighbors: single-copy +1/-1 plus block swaps when constrained
        seen_fp: set[str] = {current.fingerprint()}
        need_block_swaps = min_c >= 2 or (
            max_uniq is not None and len(current.cards) >= max_uniq
        )

        block_candidates: list[tuple[str, str, dict[str, int]]] = []
        if need_block_swaps:
            k = max(2, min_c)
            bench_k = [
                cid
                for cid in bench
                if current.cards.get(cid, 0) == 0
                and (info := validator.catalog.get_card(cid)) is not None
                and info.copy_limit >= k
                and current.leader not in partners.get(cid, set())
            ]
            # 1) Drop k of an unlocked card + add k of a 0-copy bench card
            for drop_id in reducible:
                qty = current.cards[drop_id]
                rem_after = qty - k
                if rem_after < locked.get(drop_id, 0):
                    continue
                if drop_id not in locked and rem_after != 0 and rem_after < _eff_min(drop_id):
                    continue
                for add_id in bench_k:
                    if add_id == drop_id:
                        continue
                    counts = dict(current.cards)
                    if rem_after <= 0:
                        del counts[drop_id]
                    else:
                        counts[drop_id] = rem_after
                    counts[add_id] = counts.get(add_id, 0) + k
                    block_candidates.append((drop_id, add_id, counts))

            # 2) Drop an entire min_c-copy unlocked card + add min_c to an in-deck card
            if min_c >= 2:
                for drop_id in reducible:
                    if current.cards[drop_id] != min_c or locked.get(drop_id, 0) > 0:
                        continue
                    for add_id, cur_add in current.cards.items():
                        if add_id == drop_id:
                            continue
                        info = validator.catalog.get_card(add_id)
                        if info is None or info.copy_limit - cur_add < min_c:
                            continue
                        if current.leader in partners.get(add_id, set()):
                            continue
                        counts = dict(current.cards)
                        del counts[drop_id]
                        counts[add_id] = cur_add + min_c
                        block_candidates.append((drop_id, add_id, counts))

            # 3) For min_c == 2: -1 from two distinct cards + +2 of a 0-copy bench card
            if min_c == 2 and bench_k:
                drop_minus_one = [
                    cid
                    for cid in reducible
                    if (
                        cid in locked
                        and current.cards[cid] - 1 >= locked[cid]
                    )
                    or (
                        cid not in locked
                        and current.cards[cid] - 1 >= _eff_min(cid)
                    )
                ]
                drop_pairs = [
                    (drop_minus_one[i], drop_minus_one[j])
                    for i in range(len(drop_minus_one))
                    for j in range(i + 1, len(drop_minus_one))
                ]
                rng.shuffle(drop_pairs)
                bench_shuffled = list(bench_k)
                rng.shuffle(bench_shuffled)
                pair_cap = max(max_neighbors_per_step * 2, 40)
                added_triples = 0
                for d1, d2 in drop_pairs:
                    if added_triples >= pair_cap:
                        break
                    for add_id in bench_shuffled:
                        counts = dict(current.cards)
                        counts[d1] -= 1
                        if counts[d1] <= 0:
                            del counts[d1]
                        counts[d2] -= 1
                        if counts[d2] <= 0:
                            del counts[d2]
                        counts[add_id] = counts.get(add_id, 0) + 2
                        block_candidates.append((f"{d1}+{d2}", add_id, counts))
                        added_triples += 1
                        if added_triples >= pair_cap:
                            break
            rng.shuffle(block_candidates)

        pairs = [(d, a) for d in reducible for a in add_targets if d != a]
        rng.shuffle(pairs)

        block_neighbors: list[tuple[str, str, Deck]] = []
        single_neighbors: list[tuple[str, str, Deck]] = []
        block_reserve = (
            max_neighbors_per_step // 2 if (block_candidates and pairs) else max_neighbors_per_step
        )
        leftover_blocks: list[tuple[str, str, dict[str, int]]] = []
        for idx, (drop_id, add_id, counts) in enumerate(block_candidates):
            if len(block_neighbors) >= block_reserve:
                leftover_blocks = block_candidates[idx:]
                break
            cand = _validate_candidate(counts, seen_fp)
            if cand is not None:
                block_neighbors.append((drop_id, add_id, cand))

        single_cap = max_neighbors_per_step - len(block_neighbors)
        for drop_id, add_id in pairs:
            if len(single_neighbors) >= single_cap:
                break
            counts = dict(current.cards)
            counts[drop_id] -= 1
            if counts[drop_id] <= 0:
                del counts[drop_id]
            counts[add_id] = counts.get(add_id, 0) + 1
            cand = _validate_candidate(counts, seen_fp)
            if cand is not None:
                single_neighbors.append((drop_id, add_id, cand))

        neighbors: list[tuple[str, str, Deck]] = block_neighbors + single_neighbors
        if len(neighbors) < max_neighbors_per_step and leftover_blocks:
            for drop_id, add_id, counts in leftover_blocks:
                if len(neighbors) >= max_neighbors_per_step:
                    break
                cand = _validate_candidate(counts, seen_fp)
                if cand is not None:
                    neighbors.append((drop_id, add_id, cand))

        if not neighbors:
            break

        step_prefix = f"{seed_prefix}-p{step}"
        results = evaluator.evaluate_many(
            [current, *[n[2] for n in neighbors]],
            polish_seeds,
            step_prefix,
            candidate_model=candidate_model,
            candidate_meta=candidate_meta,
        )
        base_res = results[0]
        base_obj = compute_objective_score(
            base_res,
            objective=obj,
            minimax_alpha=minimax_alpha,
            cvar_k=cvar_k,
            consistency_penalty=consistency_penalty,
        )
        base_min_wr, base_worst_opp = _min_matchup_wr(
            base_res, exclude_mirrors=exclude_mirrors
        )

        best_move: tuple[
            str, str, Deck, EvalResult, float, float, float, int, float, float | None, float, int
        ] | None = None
        for (drop_id, add_id, cand), res in zip(neighbors, results[1:]):
            diff = paired_difference(res.per_game_outcomes, base_res.per_game_outcomes)
            cand_obj = compute_objective_score(
                res,
                objective=obj,
                minimax_alpha=minimax_alpha,
                cvar_k=cvar_k,
                consistency_penalty=consistency_penalty,
            )
            cand_min_wr, _ = _min_matchup_wr(res, exclude_mirrors=exclude_mirrors)
            if base_worst_opp is not None:
                opp_prefix = f"{base_worst_opp}|"
                base_worst_out = {
                    k: v
                    for k, v in base_res.per_game_outcomes.items()
                    if k.startswith(opp_prefix)
                }
                cand_worst_out = {
                    k: v
                    for k, v in res.per_game_outcomes.items()
                    if k.startswith(opp_prefix)
                }
                worst_diff = paired_difference(cand_worst_out, base_worst_out)
                min_pair_z = worst_diff.z_score
                min_pair_n = worst_diff.n_pairs
            else:
                min_pair_z = 0.0
                min_pair_n = 0

            rank_key = (
                (diff.delta, cand_obj - base_obj)
                if obj == "weighted"
                else (cand_obj - base_obj, diff.delta)
            )
            if best_move is None:
                best_move = (
                    drop_id,
                    add_id,
                    cand,
                    res,
                    diff.delta,
                    diff.se,
                    diff.z_score,
                    diff.n_pairs,
                    cand_obj,
                    cand_min_wr,
                    min_pair_z,
                    min_pair_n,
                )
            else:
                prev_key = (
                    (best_move[4], best_move[8] - base_obj)
                    if obj == "weighted"
                    else (best_move[8] - base_obj, best_move[4])
                )
                if rank_key > prev_key:
                    best_move = (
                        drop_id,
                        add_id,
                        cand,
                        res,
                        diff.delta,
                        diff.se,
                        diff.z_score,
                        diff.n_pairs,
                        cand_obj,
                        cand_min_wr,
                        min_pair_z,
                        min_pair_n,
                    )

        assert best_move is not None
        (
            drop_id,
            add_id,
            cand,
            cand_res,
            delta,
            se,
            z_score,
            n_pairs,
            cand_obj,
            cand_min_wr,
            min_pair_z,
            min_pair_n,
        ) = best_move
        if obj == "weighted":
            accepted = n_pairs >= 2 and delta > 0.0 and z_score >= z_threshold
        else:
            eff_z = min(z_threshold, 1.5)
            obj_improved = cand_obj > base_obj + 1e-12
            min_wr_improved = (
                cand_min_wr is not None
                and base_min_wr is not None
                and cand_min_wr > base_min_wr + 1e-12
            )
            accepted = obj_improved and (
                (n_pairs >= 2 and delta >= 0.0 and z_score >= eff_z)
                or (min_pair_n >= 2 and min_wr_improved and min_pair_z >= eff_z)
            )
        entry = {
            "step": step,
            "drop": drop_id,
            "add": add_id,
            "delta_wr": delta,
            "se": se,
            "z_score": z_score,
            "n_pairs": n_pairs,
            "accepted": accepted,
            "base_wr": base_res.weighted_wr,
            "objective": obj,
            "base_obj": base_obj,
            "cand_obj": cand_obj,
            "base_min_wr": base_min_wr,
            "cand_min_wr": cand_min_wr,
            "min_matchup_z": min_pair_z,
        }
        log.append(entry)
        print(
            f"[polish] step {step + 1}/{max_steps}: -{drop_id} +{add_id} "
            f"Δ={delta:+.4f} SE={se:.4f} z={z_score:.2f} "
            f"obj={base_obj:.4f}->{cand_obj:.4f} accepted={accepted}",
            flush=True,
        )
        if on_step_complete is not None:
            on_step_complete(step, cand if accepted else current, cand_res if accepted else base_res, entry)
        if not accepted:
            break
        current = cand
        # Refresh bench pool relative to updated deck
        bench = _build_polish_bench(current, ranked_pool, validator, legal_pool)

    return current, log
