"""Advanced search primitives: objective scoring, UCB1 bandit screening, MAP-Elites, and trait-package mutation."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Any

from .evaluator import EvalResult, PairedEvaluator
from .legality import CardCatalog, CardInfo, Deck, DeckValidator
from .model import CompactScorerPyTorch, LoadedPackMeta


def compute_objective_score(
    result: EvalResult,
    objective: str = "weighted",
    minimax_alpha: float = 0.25,
    *,
    cvar_k: int = 3,
    consistency_penalty: float = 0.015,
) -> float:
    """Compute scalar optimization score from an EvalResult.

    Supported objectives:
      - ``"weighted"``: returns ``result.weighted_wr``.
      - ``"minimax_blend"``: returns ``(1 - alpha) * weighted_wr + alpha * min_matchup_wr``
        computed over matchups with ``games > 0`` (``alpha`` clamped to ``[0.0, 1.0]``).
      - ``"robust_core"``: returns ``(1 - alpha) * weighted_wr + alpha * cvar_wr - penalty``,
        where ``cvar_wr`` averages the worst ``cvar_k`` non-mirror matchups with ``games > 0``
        (falling back to all played matchups) and ``penalty`` softly discourages excessive
        1-ofs, 2-ofs, and high unique card counts, capped at ``consistency_penalty``.
    """
    obj = objective.strip().lower()
    if obj == "weighted":
        return float(result.weighted_wr)
    if obj == "minimax_blend":
        alpha = max(0.0, min(1.0, float(minimax_alpha)))
        played_wrs = [m.win_rate for m in result.per_matchup if m.games > 0]
        if not played_wrs:
            return float(result.weighted_wr)
        min_wr = min(played_wrs)
        return (1.0 - alpha) * float(result.weighted_wr) + alpha * float(min_wr)
    if obj == "robust_core":
        alpha = max(0.0, min(1.0, float(minimax_alpha)))
        non_mirror_wrs = [
            m.win_rate for m in result.per_matchup if m.games > 0 and not m.is_mirror
        ]
        played_wrs = (
            non_mirror_wrs
            if non_mirror_wrs
            else [m.win_rate for m in result.per_matchup if m.games > 0]
        )
        if played_wrs:
            played_wrs.sort()
            k = max(1, min(int(cvar_k), len(played_wrs)))
            cvar_wr = sum(played_wrs[:k]) / k
        else:
            cvar_wr = float(result.weighted_wr)
        n_one_ofs = sum(1 for q in result.deck.cards.values() if q == 1)
        n_two_ofs = sum(1 for q in result.deck.cards.values() if q == 2)
        extra_unique = max(0, len(result.deck.cards) - 14)
        raw_pen = 0.004 * n_one_ofs + 0.001 * n_two_ofs + 0.0015 * extra_unique
        penalty = min(max(0.0, float(consistency_penalty)), raw_pen)
        return (1.0 - alpha) * float(result.weighted_wr) + alpha * float(cvar_wr) - penalty
    raise ValueError(
        f"Unknown objective {objective!r}; expected 'weighted', 'minimax_blend', or 'robust_core'."
    )


def _build_probe_deck(
    anchor: Deck,
    card: CardInfo,
    validator: DeckValidator,
    rng: random.Random,
    pool: list[CardInfo],
) -> tuple[Deck, bool] | None:
    """Build a strictly legal 50-card probe deck and flag whether it tested removal."""
    if card.card_number in validator.constraints.banned_cards:
        return None
    locked = validator.constraints.locked_cards
    target_qty = min(max(locked.get(card.card_number, 0), min(4, card.copy_limit)), card.copy_limit)
    current_qty = anchor.cards.get(card.card_number, 0)

    if current_qty >= target_qty:
        drop_to = locked.get(card.card_number, 0)
        if current_qty <= drop_to:
            return None
        counts = dict(anchor.cards)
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
        if probe.fingerprint() == anchor.fingerprint():
            return None
        return probe, True

    partners = validator.banned_partner_map().get(card.card_number, set())
    if anchor.leader in partners or any(p in locked for p in partners):
        return None

    counts = {k: v for k, v in anchor.cards.items() if k not in partners}
    counts[card.card_number] = target_qty

    reducible = [
        k
        for k in sorted(counts.keys())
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
    if probe.fingerprint() == anchor.fingerprint():
        return None
    return probe, False


def bandit_screen_full_pool(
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
    rounds: int = 3,
    chunk_size: int = 24,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, float], list[str], Deck]:
    """Multi-round UCB1 / successive-elimination bandit screening over the legal card pool.

    Round 0 probes every eligible card with a small shared-seed budget. Subsequent
    rounds concentrate additional paired seeds on top empirical cards plus the highest-UCB
    uncertain cards, accumulating paired ΔWR vs the anchor across rounds without seed reuse.
    Returns ``(scores_by_card_id, ranked_card_ids_desc, anchor_deck)``.
    """
    rng = random.Random(rng_seed)
    pool = validator.legal_pool(leader_id)
    if not pool:
        raise ValueError(f"Legal card pool for {leader_id} is empty.")

    human = validator.catalog.default_community_deck(leader_id)
    if human is not None and not validator.validate(human):
        anchor = human
    else:
        anchor = validator.sample_random_deck(leader_id, rng, pool=pool)

    scores: dict[str, float] = {c.card_number: 0.0 for c in pool}
    if screen_seeds <= 0:
        ranked = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
        return scores, ranked, anchor

    cards_to_probe = list(pool)
    if max_cards is not None and len(cards_to_probe) > max_cards:
        anchor_set = set(anchor.cards.keys())
        in_anchor = [c for c in cards_to_probe if c.card_number in anchor_set]
        rest = [c for c in cards_to_probe if c.card_number not in anchor_set]
        rng.shuffle(rest)
        cards_to_probe = (in_anchor + rest)[:max_cards]

    probe_map: dict[str, tuple[Deck, bool]] = {}
    for card in cards_to_probe:
        built = _build_probe_deck(anchor, card, validator, rng, pool)
        if built is not None:
            probe_map[card.card_number] = built

    if not probe_map:
        ranked = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
        return scores, ranked, anchor

    eff_rounds = min(max(1, int(rounds)), int(screen_seeds))
    base_seeds, rem = divmod(int(screen_seeds), eff_rounds)
    round_budgets = [base_seeds + (1 if r < rem else 0) for r in range(eff_rounds)]
    eff_chunk = max(1, int(chunk_size))

    sum_diff: dict[str, float] = {cid: 0.0 for cid in probe_map}
    sum_sq: dict[str, float] = {cid: 0.0 for cid in probe_map}
    n_pairs: dict[str, int] = {cid: 0 for cid in probe_map}
    all_probe_ids = sorted(probe_map.keys())
    total_pulls = 0

    planned_games_total = 0
    for r_idx, r_seeds in enumerate(round_budgets):
        if r_idx == 0 or len(all_probe_ids) <= 2:
            cnt = len(all_probe_ids)
        else:
            cnt = max(1, min(len(all_probe_ids), math.ceil(len(all_probe_ids) * (0.5 ** r_idx))))
        planned_games_total += (1 + cnt) * r_seeds * 2

    if on_progress is not None:
        on_progress(
            {
                "round": 0,
                "rounds": eff_rounds,
                "cards_done": 0,
                "cards_total": len(all_probe_ids),
                "round_seeds": round_budgets[0],
                "top_card": None,
                "top_delta": 0.0,
                "planned_games_total": planned_games_total,
            }
        )

    for r, r_seeds in enumerate(round_budgets):
        if r == 0 or len(all_probe_ids) <= 2:
            active_ids = list(all_probe_ids)
        else:
            target_k = max(1, min(len(all_probe_ids), math.ceil(len(all_probe_ids) * (0.5 ** r))))
            # Always keep half for top empirical performers, fill remainder by UCB uncertainty.
            top_k = max(1, target_k // 2)
            means = {
                cid: (sum_diff[cid] / n_pairs[cid]) if n_pairs[cid] > 0 else 0.0
                for cid in all_probe_ids
            }
            ranked_by_mean = sorted(all_probe_ids, key=lambda cid: (-means[cid], cid))
            selected = ranked_by_mean[:top_k]
            selected_set = set(selected)

            log_total = math.log(max(total_pulls, 2))
            ucb_scores: list[tuple[float, str]] = []
            for cid in all_probe_ids:
                if cid in selected_set:
                    continue
                n_i = n_pairs[cid]
                if n_i == 0:
                    ucb = float("inf")
                else:
                    mean_i = means[cid]
                    var_i = (
                        max(0.0, (sum_sq[cid] - n_i * mean_i * mean_i) / (n_i - 1))
                        if n_i > 1
                        else 0.25
                    )
                    se_i = math.sqrt(var_i / n_i)
                    ucb = mean_i + se_i + 0.5 * math.sqrt(log_total / n_i)
                ucb_scores.append((ucb, cid))
            ucb_scores.sort(key=lambda pair: (-pair[0], pair[1]))
            need = target_k - len(selected)
            selected.extend(cid for _, cid in ucb_scores[:need])
            active_ids = selected

        round_prefix = f"{seed_prefix}:r{r}"
        anchor_res = evaluator.evaluate(
            anchor,
            r_seeds,
            round_prefix,
            candidate_model=candidate_model,
            candidate_meta=candidate_meta,
        )
        anchor_outcomes = anchor_res.per_game_outcomes

        for start in range(0, len(active_ids), eff_chunk):
            chunk_ids = active_ids[start : start + eff_chunk]
            chunk_decks = [probe_map[cid][0] for cid in chunk_ids]
            res_list = evaluator.evaluate_many(
                chunk_decks,
                r_seeds,
                round_prefix,
                candidate_model=candidate_model,
                candidate_meta=candidate_meta,
            )
            for cid, res in zip(chunk_ids, res_list):
                is_removal = probe_map[cid][1]
                probe_outcomes = res.per_game_outcomes
                for gk, a_val in anchor_outcomes.items():
                    if gk not in probe_outcomes:
                        continue
                    diff = float(a_val - probe_outcomes[gk]) if is_removal else float(probe_outcomes[gk] - a_val)
                    sum_diff[cid] += diff
                    sum_sq[cid] += diff * diff
                    n_pairs[cid] += 1
                    total_pulls += 1

            cards_done = min(len(active_ids), start + len(chunk_ids))
            probed = [(cid, sum_diff[cid] / n_pairs[cid]) for cid in all_probe_ids if n_pairs[cid] > 0]
            if probed:
                best_cid, best_delta = max(probed, key=lambda kv: (kv[1], kv[0]))
            else:
                best_cid, best_delta = None, 0.0
            print(
                f"[stage1-screen] round {r + 1}/{eff_rounds} · cards {cards_done}/{len(active_ids)}"
                f" · best={best_cid or '-'} ({best_delta:+.3f})",
                flush=True,
            )
            if on_progress is not None:
                on_progress(
                    {
                        "round": r + 1,
                        "rounds": eff_rounds,
                        "cards_done": cards_done,
                        "cards_total": len(active_ids),
                        "round_seeds": r_seeds,
                        "top_card": best_cid,
                        "top_delta": best_delta,
                        "planned_games_total": planned_games_total,
                    }
                )

    for cid in all_probe_ids:
        if n_pairs[cid] > 0:
            scores[cid] = sum_diff[cid] / n_pairs[cid]

    ranked = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
    return scores, ranked, anchor


def _behavior_niche(deck: Deck, catalog: CardCatalog) -> tuple[int, int]:
    """Map a deck to a discrete ``(non_counter_bucket, avg_cost_bucket)`` niche."""
    non_counter = 0
    cost_sum = 0.0
    cost_count = 0
    for cn, qty in deck.cards.items():
        info = catalog.cards.get(cn)
        if info is None:
            continue
        if info.is_non_counter:
            non_counter += qty
        if info.cost is not None:
            cost_sum += float(info.cost) * qty
            cost_count += qty
    avg_cost = (cost_sum / cost_count) if cost_count > 0 else 0.0
    return (non_counter // 4, round(avg_cost * 2.0))


def map_elites_select(
    ranked: list[tuple[Deck, EvalResult]],
    catalog: CardCatalog,
    elites: int,
    *,
    objective: str = "weighted",
    minimax_alpha: float = 0.25,
    cvar_k: int = 3,
    consistency_penalty: float = 0.015,
) -> list[Deck]:
    """Select top global elites plus best decks from distinct behavioral niches.

    Preserves at least ``max(1, elites // 2)`` top global elites (by objective score)
    and fills remaining slots up to ``elites`` with the highest-scoring deck from each
    unoccupied ``(non_counter_bucket, avg_cost_bucket)`` niche before backfilling globally.
    """
    if elites <= 0 or not ranked:
        return []

    scored: list[tuple[float, int, Deck]] = []
    seen_fps: set[str] = set()
    for idx, (deck, res) in enumerate(ranked):
        fp = deck.fingerprint()
        if fp in seen_fps:
            continue
        seen_fps.add(fp)
        score = compute_objective_score(
            res,
            objective=objective,
            minimax_alpha=minimax_alpha,
            cvar_k=cvar_k,
            consistency_penalty=consistency_penalty,
        )
        scored.append((score, idx, deck))

    scored.sort(key=lambda item: (-item[0], item[1]))
    if len(scored) <= elites:
        return [deck for _, _, deck in scored]

    global_quota = max(1, elites // 2)
    selected: list[Deck] = []
    selected_fps: set[str] = set()
    occupied_niches: set[tuple[int, int]] = set()

    for _, _, deck in scored[:global_quota]:
        selected.append(deck)
        selected_fps.add(deck.fingerprint())
        occupied_niches.add(_behavior_niche(deck, catalog))

    niche_best: dict[tuple[int, int], tuple[float, int, Deck]] = {}
    for score, idx, deck in scored[global_quota:]:
        niche = _behavior_niche(deck, catalog)
        if niche in occupied_niches:
            continue
        prev = niche_best.get(niche)
        if prev is None or (score, -idx) > (prev[0], -prev[1]):
            niche_best[niche] = (score, idx, deck)

    niche_candidates = sorted(niche_best.values(), key=lambda item: (-item[0], item[1]))
    for _, _, deck in niche_candidates:
        if len(selected) >= elites:
            break
        fp = deck.fingerprint()
        if fp in selected_fps:
            continue
        selected.append(deck)
        selected_fps.add(fp)

    if len(selected) < elites:
        for _, _, deck in scored:
            if len(selected) >= elites:
                break
            fp = deck.fingerprint()
            if fp not in selected_fps:
                selected.append(deck)
                selected_fps.add(fp)

    return selected


def _attempt_package_drop_and_add(
    leader_id: str,
    base_counts: dict[str, int],
    cand: CardInfo,
    qty_to_add: int,
    validator: DeckValidator,
    rng: random.Random,
    prefer_drop_trait: str | None = None,
) -> Deck | None:
    """Attempt replacing unlocked cards (and any unlocked banned partners) with ``cand``."""
    locked = validator.constraints.locked_cards
    partners = validator.banned_partner_map().get(cand.card_number, set())
    if leader_id in partners or any(p in locked for p in partners):
        return None
    if cand.card_number in validator.constraints.banned_cards:
        return None

    counts = dict(base_counts)
    room = cand.copy_limit - counts.get(cand.card_number, 0)
    add_n = min(qty_to_add, room)
    if add_n <= 0:
        return None

    # Drop any unlocked banned partners first.
    removed = 0
    for p in list(partners):
        if p in counts:
            removed += counts.pop(p)

    # Compute how many additional unlocked copies must be trimmed to keep total == 50.
    counts[cand.card_number] = counts.get(cand.card_number, 0) + add_n
    excess = sum(counts.values()) - 50

    while excess > 0:
        reducible = [
            cn for cn, q in counts.items() if cn != cand.card_number and q > locked.get(cn, 0)
        ]
        if not reducible:
            return None
        if prefer_drop_trait is not None:
            off_trait = [
                cn
                for cn in reducible
                if (info := validator.catalog.cards.get(cn)) is None or prefer_drop_trait not in info.types
            ]
            choices = off_trait if off_trait else reducible
        else:
            choices = reducible
        drop_id = rng.choice(choices)
        take = min(excess, counts[drop_id] - locked.get(drop_id, 0))
        counts[drop_id] -= take
        excess -= take
        if counts[drop_id] <= 0:
            del counts[drop_id]

    if sum(counts.values()) < 50:
        # Happens only when removed banned partners exceeded add_n; bail cleanly so caller can repair/retry.
        return None

    trial = Deck(leader=leader_id, cards=counts)
    if not validator.validate(trial):
        return trial
    return None


def synergy_package_mutate(
    deck: Deck,
    validator: DeckValidator,
    rng: random.Random,
    pool: list[CardInfo],
    card_weights: dict[str, float],
) -> Deck:
    """Swap a 2–4 copy synergy package sharing Leader or in-deck trait types.

    Prefers dropping off-trait unlocked cards to preserve tribal cohesion. Falls back
    cleanly to a weighted single/copy swap when the trait pool is exhausted or blocked
    by legality constraints, always returning a strictly legal 50-card deck.
    """
    counts = dict(deck.cards)
    if not pool:
        return deck.copy()

    locked = validator.constraints.locked_cards
    partners = validator.banned_partner_map()
    reducible_any = any(q > locked.get(cn, 0) for cn, q in counts.items())
    if not reducible_any:
        return deck.copy()

    # Collect traits weighted by Leader affinity and current deck concentration.
    trait_weights: dict[str, float] = {}
    leader_info = validator.catalog.get_card(deck.leader)
    if leader_info is not None:
        for t in leader_info.types:
            trait_weights[t] = trait_weights.get(t, 0.0) + 4.0
    for cn, qty in counts.items():
        info = validator.catalog.cards.get(cn)
        if info is None:
            continue
        for t in info.types:
            trait_weights[t] = trait_weights.get(t, 0.0) + float(qty)

    # Index eligible pool cards (can still add >= 1 copy and not banned with Leader/locked).
    user_banned = frozenset(validator.constraints.banned_cards)
    eligible_by_trait: dict[str, list[CardInfo]] = {}
    eligible_all: list[CardInfo] = []
    for c in pool:
        if c.card_number in user_banned:
            continue
        if counts.get(c.card_number, 0) >= c.copy_limit:
            continue
        blocked = partners.get(c.card_number, set())
        if deck.leader in blocked or any(p in locked for p in blocked):
            continue
        eligible_all.append(c)
        for t in c.types:
            if t in trait_weights:
                eligible_by_trait.setdefault(t, []).append(c)

    # 0. ~25% of package mutations draw high-scoring or unexplored off-trait sleepers.
    off_trait_all = [c for c in eligible_all if not any(t in trait_weights for t in c.types)]
    if off_trait_all and rng.random() < 0.25:
        off_new_pkg = [
            c
            for c in off_trait_all
            if counts.get(c.card_number, 0) == 0 and c.copy_limit >= 2
        ]
        off_pkg = [
            c for c in off_trait_all if c.copy_limit - counts.get(c.card_number, 0) >= 2
        ]
        off_cands = off_new_pkg or off_pkg or off_trait_all
        cw = [max(0.05, float(card_weights.get(c.card_number, 0.5))) for c in off_cands]
        for _attempt in range(min(6, len(off_cands) * 2)):
            cand = rng.choices(off_cands, weights=cw, k=1)[0]
            room = cand.copy_limit - counts.get(cand.card_number, 0)
            pkg_qty = rng.randint(2, min(4, room)) if room >= 2 else 1
            mutated = _attempt_package_drop_and_add(
                deck.leader,
                counts,
                cand,
                pkg_qty,
                validator,
                rng,
                prefer_drop_trait=None,
            )
            if mutated is not None:
                return mutated

    # 1. Try 2–4 copy trait-package swap across weighted traits.
    viable_traits = [
        t
        for t, cs in eligible_by_trait.items()
        if any(c.copy_limit - counts.get(c.card_number, 0) >= 2 for c in cs)
    ]
    rng_traits = list(viable_traits)
    max_trait_tries = min(6, len(rng_traits))
    for _ in range(max_trait_tries):
        tw = [max(0.1, trait_weights.get(t, 1.0)) for t in rng_traits]
        trait = rng.choices(rng_traits, weights=tw, k=1)[0]
        rng_traits.remove(trait)
        cands = [
            c
            for c in eligible_by_trait[trait]
            if c.copy_limit - counts.get(c.card_number, 0) >= 2
        ]
        if not cands:
            continue
        cw = [max(0.05, float(card_weights.get(c.card_number, 0.5))) for c in cands]
        for _attempt in range(min(4, len(cands))):
            cand = rng.choices(cands, weights=cw, k=1)[0]
            room = cand.copy_limit - counts.get(cand.card_number, 0)
            pkg_qty = rng.randint(2, min(4, room))
            mutated = _attempt_package_drop_and_add(
                deck.leader,
                counts,
                cand,
                pkg_qty,
                validator,
                rng,
                prefer_drop_trait=trait,
            )
            if mutated is not None:
                return mutated

    # 2. Fallback: weighted single/copy swap (1–3 copies) from full eligible pool.
    if eligible_all:
        cw = [max(0.05, float(card_weights.get(c.card_number, 0.5))) for c in eligible_all]
        for _attempt in range(min(12, len(eligible_all) * 2)):
            cand = rng.choices(eligible_all, weights=cw, k=1)[0]
            room = cand.copy_limit - counts.get(cand.card_number, 0)
            swap_qty = rng.randint(1, min(3, room))
            mutated = _attempt_package_drop_and_add(
                deck.leader,
                counts,
                cand,
                swap_qty,
                validator,
                rng,
                prefer_drop_trait=None,
            )
            if mutated is not None:
                return mutated

        # Final constraint-aware fallback via validator.repair() on a single-card nudge.
        cand = rng.choices(eligible_all, weights=cw, k=1)[0]
        blocked = partners.get(cand.card_number, set())
        trial = {k: v for k, v in counts.items() if k not in blocked}
        add_n = min(rng.randint(1, 2), cand.copy_limit - trial.get(cand.card_number, 0))
        if add_n > 0:
            trial[cand.card_number] = trial.get(cand.card_number, 0) + add_n
            return validator.repair(deck.leader, trial, rng, pool=pool, card_weights=card_weights)

    return validator.repair(deck.leader, counts, rng, pool=pool, card_weights=card_weights)
