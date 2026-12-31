"""Statistical analysis: paired differences, card ablation, attribution, and human diff."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .evaluator import CardGameStats, PairedEvaluator
from .legality import CardCatalog, Deck, DeckValidator
from .model import CompactScorerPyTorch, LoadedPackMeta


@dataclass
class PairedDiff:
    delta: float
    se: float
    z_score: float
    ci95_low: float
    ci95_high: float
    n_pairs: int
    wins_a_only: int
    wins_b_only: int


def paired_difference(
    outcomes_a: dict[str, int],
    outcomes_b: dict[str, int],
) -> PairedDiff:
    """Compute paired win-rate difference `A - B` over shared game keys.

    Matches identical (opponent, seed, seat) pairs so draw variance cancels.
    """
    shared = sorted(set(outcomes_a.keys()) & set(outcomes_b.keys()))
    n = len(shared)
    if n == 0:
        return PairedDiff(0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0)
    diffs = [int(outcomes_a[k]) - int(outcomes_b[k]) for k in shared]
    wins_a_only = sum(1 for d in diffs if d == 1)
    wins_b_only = sum(1 for d in diffs if d == -1)
    mean = sum(diffs) / n
    if n > 1:
        var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = 0.0
    z = (mean / se) if se > 0 else (math.copysign(math.inf, mean) if mean != 0 else 0.0)
    return PairedDiff(
        delta=mean,
        se=se,
        z_score=z,
        ci95_low=mean - 1.96 * se,
        ci95_high=mean + 1.96 * se,
        n_pairs=n,
        wins_a_only=wins_a_only,
        wins_b_only=wins_b_only,
    )


@dataclass
class AblationEntry:
    card_id: str
    card_name: str
    copies: int
    replacement_id: str
    delta_wr: float  # champion WR - ablated WR (positive => card helps deck)
    se: float
    z_score: float
    n_pairs: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "card_name": self.card_name,
            "copies": self.copies,
            "replacement_id": self.replacement_id,
            "ablation_delta_wr": self.delta_wr,
            "ablation_se": self.se,
            "ablation_z": self.z_score,
            "ablation_pairs": self.n_pairs,
        }


class AblationAnalyzer:
    """Measures paired ΔWR when cutting 1 copy of each card for the top bench substitute."""

    def __init__(self, evaluator: PairedEvaluator, validator: DeckValidator) -> None:
        self.evaluator = evaluator
        self.validator = validator

    def _pick_replacement(self, deck: Deck, exclude_id: str, ranked_pool: list[str]) -> str:
        partners = self.validator.banned_partner_map()
        for cid in ranked_pool:
            if cid == exclude_id:
                continue
            info = self.validator.catalog.get_card(cid)
            if info is None:
                continue
            if deck.cards.get(cid, 0) >= info.copy_limit:
                continue
            blocked = partners.get(cid, set())
            if deck.leader in blocked or any(deck.cards.get(p, 0) > 0 for p in blocked):
                continue
            return cid
        raise RuntimeError(f"Could not find legal replacement card for {exclude_id}")

    def analyze(
        self,
        champion: Deck,
        ranked_pool: list[str],
        *,
        total_seeds: int,
        seed_prefix: str = "ablation",
        top_n: int = 20,
        candidate_model: CompactScorerPyTorch | None = None,
        candidate_meta: LoadedPackMeta | None = None,
    ) -> list[AblationEntry]:
        locked = self.validator.constraints.locked_cards
        eligible = [
            (cid, qty)
            for cid, qty in champion.cards.items()
            if qty > locked.get(cid, 0)
        ]
        # Analyze cards sorted by copy count desc, then card_id
        eligible.sort(key=lambda kv: (-kv[1], kv[0]))
        targets = eligible[:top_n]
        if not targets:
            return []

        ablated_decks: list[Deck] = []
        meta_rows: list[tuple[str, int, str]] = []
        for cid, qty in targets:
            rep_id = self._pick_replacement(champion, cid, ranked_pool)
            counts = dict(champion.cards)
            counts[cid] = qty - 1
            if counts[cid] <= 0:
                del counts[cid]
            counts[rep_id] = counts.get(rep_id, 0) + 1
            d = Deck(leader=champion.leader, cards=counts)
            if self.validator.validate(d):
                continue
            ablated_decks.append(d)
            meta_rows.append((cid, qty, rep_id))

        if not ablated_decks:
            return []

        # Evaluate champion + all ablated variants simultaneously on identical seeds
        all_results = self.evaluator.evaluate_many(
            [champion, *ablated_decks],
            total_seeds,
            seed_prefix,
            candidate_model=candidate_model,
            candidate_meta=candidate_meta,
            track_cards=False,
        )
        champ_res = all_results[0]
        entries: list[AblationEntry] = []
        for (cid, qty, rep_id), ab_res in zip(meta_rows, all_results[1:]):
            diff = paired_difference(champ_res.per_game_outcomes, ab_res.per_game_outcomes)
            info = self.validator.catalog.get_card(cid)
            entries.append(
                AblationEntry(
                    card_id=cid,
                    card_name=info.name if info else cid,
                    copies=qty,
                    replacement_id=rep_id,
                    delta_wr=diff.delta,
                    se=diff.se,
                    z_score=diff.z_score,
                    n_pairs=diff.n_pairs,
                )
            )
        entries.sort(key=lambda e: -e.delta_wr)
        return entries


def merge_card_attribution(
    deck: Deck,
    catalog: CardCatalog,
    card_stats: dict[str, CardGameStats],
    ablation_entries: list[AblationEntry],
) -> list[dict[str, Any]]:
    """Combine ablation ΔWR with game-log opening/drawn/played WR into one ranked table."""
    ab_map = {e.card_id: e for e in ablation_entries}
    rows: list[dict[str, Any]] = []
    for cid, qty in sorted(deck.cards.items()):
        info = catalog.get_card(cid)
        cs = card_stats.get(cid, CardGameStats()).to_dict()
        ab = ab_map.get(cid)
        rows.append(
            {
                "card_id": cid,
                "name": info.name if info else cid,
                "category": info.category if info else "",
                "cost": info.cost if info else None,
                "counter": info.counter if info else None,
                "copies": qty,
                "ablation_replacement": ab.replacement_id if ab else "",
                "ablation_delta_wr": ab.delta_wr if ab else None,
                "ablation_se": ab.se if ab else None,
                "ablation_z": ab.z_score if ab else None,
                "opening_games": cs["opening_games"],
                "opening_wr": cs["opening_wr"],
                "drawn_games": cs["drawn_games"],
                "drawn_wr": cs["drawn_wr"],
                "played_games": cs["played_games"],
                "played_wr": cs["played_wr"],
                "play_rate": cs["play_rate"],
            }
        )
    rows.sort(
        key=lambda r: (
            -(r["ablation_delta_wr"] if r["ablation_delta_wr"] is not None else -99.0),
            -r["copies"],
            r["card_id"],
        )
    )
    return rows


def human_vs_champion_diff(
    champion: Deck,
    human: Deck | None,
    catalog: CardCatalog,
) -> dict[str, Any]:
    """Compare champion 50-card list against human tournament baseline."""
    champ_profile = catalog.deck_profile(champion)
    if human is None:
        return {
            "has_human_baseline": False,
            "shared_cards": 0,
            "overlap_pct": 0.0,
            "champion_profile": champ_profile,
            "human_profile": None,
            "diff_rows": [],
        }
    human_profile = catalog.deck_profile(human)
    all_ids = sorted(set(champion.cards.keys()) | set(human.cards.keys()))
    shared = sum(min(champion.cards.get(c, 0), human.cards.get(c, 0)) for c in all_ids)
    diff_rows = []
    for cid in all_ids:
        ch = champion.cards.get(cid, 0)
        hu = human.cards.get(cid, 0)
        if ch == hu:
            continue
        info = catalog.get_card(cid)
        diff_rows.append(
            {
                "card_id": cid,
                "name": info.name if info else cid,
                "human_copies": hu,
                "champion_copies": ch,
                "delta": ch - hu,
            }
        )
    diff_rows.sort(key=lambda r: (-abs(r["delta"]), -r["delta"], r["card_id"]))
    return {
        "has_human_baseline": True,
        "shared_cards": shared,
        "overlap_pct": shared / 50.0,
        "champion_profile": champ_profile,
        "human_profile": human_profile,
        "diff_rows": diff_rows,
    }
