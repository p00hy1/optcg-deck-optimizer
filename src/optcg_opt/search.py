"""Hybrid Full-Open deck optimizer: single-card screening, paired-seed GA with Successive Halving, and >2 SE greedy polish."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Callable

from .analysis import paired_difference
from .evaluator import EvalResult, PairedEvaluator
from .legality import CardInfo, Deck, DeckValidator
from .model import CompactScorerPyTorch, LoadedPackMeta


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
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
        return validator.repair(anchor.leader, counts, rng, pool=pool)

    partners = validator.banned_partner_map().get(card.card_number, set())
    if anchor.leader in partners or any(p in locked for p in partners):
        return None

    counts = {k: v for k, v in anchor.cards.items() if k not in partners}
    need = target_qty - counts.get(card.card_number, 0)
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
    return validator.repair(anchor.leader, counts, rng, pool=pool)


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

    scores: dict[str, float] = {c.card_number: 0.0 for c in pool}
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
) -> Deck:
    sample = rng.sample(ranked, k=min(k, len(ranked)))
    sample.sort(key=lambda item: item[1].weighted_wr, reverse=True)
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
) -> dict[str, Any]:
    """Run paired-seed evolutionary search with Successive Halving and generation checkpoints."""
    pool = validator.legal_pool(leader_id)
    weights = _card_sampling_weights(card_scores, pool)
    rng = random.Random(rng_seed)

    if resume_state is not None:
        start_gen = int(resume_state["completed_generations"])
        population = [_deck_from_dict(d) for d in resume_state["population"]]
        history: list[dict[str, Any]] = list(resume_state["history"])
        if "rng_state" in resume_state:
            rng.setstate(eval(resume_state["rng_state"], {"__builtins__": {}}, {}))  # noqa: S307
        # Restore best decks cleanly
        best_deck = _deck_from_dict(resume_state["best_deck"])
        best_wr = float(resume_state["best_wr"])
        elite_decks = [_deck_from_dict(d) for d in resume_state.get("elites", [])]
    else:
        start_gen = 0
        population = build_initial_population(
            leader_id, population_size, validator, card_scores, rng, seed_decks=initial_decks
        )
        history = []
        best_deck = population[0]
        best_wr = -1.0
        elite_decks = list(population[:elites])

    stages = [max(1, int(s)) for s in halving_seeds]
    if not stages:
        stages = [4]

    for gen in range(start_gen, generations):
        gen_prefix = f"{seed_prefix}-g{gen}"
        survivors = list(population)
        last_results: list[tuple[Deck, EvalResult]] = []

        for s_idx, n_seeds in enumerate(stages):
            res_list = evaluator.evaluate_many(
                survivors,
                n_seeds,
                gen_prefix,
                candidate_model=candidate_model,
                candidate_meta=candidate_meta,
            )
            ranked = sorted(
                zip(survivors, res_list),
                key=lambda item: (item[1].weighted_wr, -item[1].weighted_se),
                reverse=True,
            )
            last_results = ranked
            if s_idx < len(stages) - 1:
                keep = max(elites, (len(ranked) + 1) // 2)
                survivors = [d for d, _ in ranked[:keep]]

        gen_best_deck, gen_best_res = last_results[0]
        mean_wr = sum(r.weighted_wr for _, r in last_results) / max(1, len(last_results))
        uniq_cards = len({cid for d in population for cid in d.cards})
        avg_copies: dict[str, float] = {}
        for d, _ in last_results[: max(elites, len(last_results))]:
            for cid, qty in d.cards.items():
                avg_copies[cid] = avg_copies.get(cid, 0.0) + qty
        denom = float(max(1, len(last_results)))
        avg_copies = {k: v / denom for k, v in avg_copies.items()}

        if gen_best_res.weighted_wr >= best_wr:
            best_wr = gen_best_res.weighted_wr
            best_deck = gen_best_deck.copy()

        elite_decks = [d.copy() for d, _ in last_results[:elites]]
        history.append(
            {
                "stage": stage_name,
                "gen": gen,
                "best_wr": gen_best_res.weighted_wr,
                "best_se": gen_best_res.weighted_se,
                "mean_wr": mean_wr,
                "unique_cards_in_pop": uniq_cards,
                "best_deck_id": gen_best_deck.short_id(),
                "best_deck_cards": dict(gen_best_deck.cards),
                "avg_copies": avg_copies,
                "seeds_final_round": stages[-1],
            }
        )
        print(
            f"[{stage_name}] gen {gen + 1}/{generations}: best={gen_best_res.weighted_wr:.3f} "
            f"(±{gen_best_res.weighted_se:.3f}) mean={mean_wr:.3f} uniq_cards={uniq_cards}",
            flush=True,
        )

        # Build next generation
        next_pop: list[Deck] = [d.copy() for d in elite_decks]
        seen = {d.fingerprint() for d in next_pop}
        attempts = 0
        while len(next_pop) < population_size and attempts < population_size * 12:
            attempts += 1
            if len(last_results) >= 2 and rng.random() < 0.55:
                p1 = _tournament_select(last_results, rng)
                p2 = _tournament_select(last_results, rng)
                child = crossover_decks(p1, p2, validator, rng, pool, weights)
                if rng.random() < 0.65:
                    child = mutate_deck(child, validator, rng, pool, weights)
            elif rng.random() < 0.12:
                # Fresh random injection keeps diversity alive
                child = validator.sample_random_deck(leader_id, rng, pool=pool, card_weights=None)
            else:
                parent = _tournament_select(last_results, rng)
                child = mutate_deck(parent, validator, rng, pool, weights)
            fp = child.fingerprint()
            if fp not in seen:
                seen.add(fp)
                next_pop.append(child)
        while len(next_pop) < population_size:
            next_pop.append(mutate_deck(elite_decks[0], validator, rng, pool, weights))
        population = next_pop

        state = {
            "stage": stage_name,
            "completed_generations": gen + 1,
            "population": [_deck_to_dict(d) for d in population],
            "elites": [_deck_to_dict(d) for d in elite_decks],
            "best_deck": _deck_to_dict(best_deck),
            "best_wr": best_wr,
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
        "history": history,
    }
    return final_state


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
    max_neighbors_per_step: int = 24,
    rng_seed: int = 99,
) -> tuple[Deck, list[dict[str, Any]]]:
    """Phase 3: greedy +1/-1 copy polish adopting changes ONLY when paired z >= 2.0."""
    rng = random.Random(rng_seed)
    current = start_deck.copy()
    locked = validator.constraints.locked_cards
    partners = validator.banned_partner_map()
    bench = [cid for cid in ranked_pool if cid not in current.cards][:12]
    log: list[dict[str, Any]] = []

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
        # Build unique legal +1/-1 swap neighbors
        neighbors: list[tuple[str, str, Deck]] = []
        seen_fp: set[str] = {current.fingerprint()}
        pairs = [(d, a) for d in reducible for a in add_targets if d != a]
        rng.shuffle(pairs)
        for drop_id, add_id in pairs:
            if len(neighbors) >= max_neighbors_per_step:
                break
            counts = dict(current.cards)
            counts[drop_id] -= 1
            if counts[drop_id] <= 0:
                del counts[drop_id]
            counts[add_id] = counts.get(add_id, 0) + 1
            cand = Deck(leader=current.leader, cards=counts)
            fp = cand.fingerprint()
            if fp in seen_fp or validator.validate(cand):
                continue
            seen_fp.add(fp)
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
        best_move: tuple[str, str, Deck, float, float, float] | None = None
        for (drop_id, add_id, cand), res in zip(neighbors, results[1:]):
            diff = paired_difference(res.per_game_outcomes, base_res.per_game_outcomes)
            if best_move is None or diff.delta > best_move[3]:
                best_move = (drop_id, add_id, cand, diff.delta, diff.se, diff.z_score)

        assert best_move is not None
        drop_id, add_id, cand, delta, se, z_score = best_move
        accepted = delta > 0.0 and z_score >= z_threshold
        entry = {
            "step": step,
            "drop": drop_id,
            "add": add_id,
            "delta_wr": delta,
            "se": se,
            "z_score": z_score,
            "accepted": accepted,
            "base_wr": base_res.weighted_wr,
        }
        log.append(entry)
        print(
            f"[polish] step {step + 1}/{max_steps}: -{drop_id} +{add_id} "
            f"Δ={delta:+.4f} SE={se:.4f} z={z_score:.2f} accepted={accepted}",
            flush=True,
        )
        if not accepted:
            break
        current = cand
        # Refresh bench pool relative to updated deck
        bench = [cid for cid in ranked_pool if cid not in current.cards][:12]

    return current, log
