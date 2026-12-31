"""Statistical analysis: paired differences, card ablation, attribution, and human diff."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import MetaOpponent
from .evaluator import CardGameStats, PairedEvaluator
from .legality import CardCatalog, Deck, DeckValidator
from .model import CompactScorerPyTorch, LoadedPackMeta

_ROLE_LABELS_ZH = {
    "core": "核心主力",
    "tech": "特定對局 Tech",
    "flex": "彈性卡位",
    "weak": "可優化／反效果",
}


def _per_opponent_paired_deltas(
    outcomes_a: dict[str, int],
    outcomes_b: dict[str, int],
) -> dict[str, float]:
    """Compute paired win-rate delta ``A - B`` per opponent ID from game keys."""
    shared = set(outcomes_a.keys()) & set(outcomes_b.keys())
    by_opp: dict[str, list[int]] = {}
    for gk in shared:
        opp_id = gk.split("|", 1)[0]
        by_opp.setdefault(opp_id, []).append(int(outcomes_a[gk]) - int(outcomes_b[gk]))
    return {
        opp_id: sum(diffs) / len(diffs)
        for opp_id, diffs in sorted(by_opp.items())
        if diffs
    }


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
    per_opponent_delta: dict[str, float] = field(default_factory=dict)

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
            "per_opponent_delta": dict(self.per_opponent_delta),
        }


class AblationAnalyzer:
    """Measures paired ΔWR when cutting 1 copy of each card for the top bench substitute."""

    def __init__(self, evaluator: PairedEvaluator, validator: DeckValidator) -> None:
        self.evaluator = evaluator
        self.validator = validator

    def _pick_replacement(self, deck: Deck, exclude_id: str, ranked_pool: list[str]) -> str:
        leader_info = self.validator.catalog.get_card(deck.leader)
        if leader_info is None:
            raise RuntimeError(f"Unknown leader {deck.leader}")
        partners = self.validator.banned_partner_map()
        for cid in ranked_pool:
            if cid == exclude_id:
                continue
            info = self.validator.catalog.get_card(cid)
            if info is None:
                continue
            if self.validator._is_card_legal_for_leader(info, leader_info) is not None:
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
            if self.validator.validate(d, check_user_constraints=False):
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
            per_opp = _per_opponent_paired_deltas(
                champ_res.per_game_outcomes, ab_res.per_game_outcomes
            )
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
                    per_opponent_delta=per_opp,
                )
            )
        entries.sort(key=lambda e: -e.delta_wr)
        return entries


def merge_card_attribution(
    deck: Deck,
    catalog: CardCatalog,
    card_stats: dict[str, CardGameStats],
    ablation_entries: list[AblationEntry],
    opponent_names: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Combine ablation ΔWR, per-opponent deltas, role diagnosis, and game-log stats."""
    ab_map = {e.card_id: e for e in ablation_entries}
    rows: list[dict[str, Any]] = []
    for cid, qty in sorted(deck.cards.items()):
        info = catalog.get_card(cid)
        cs = card_stats.get(cid, CardGameStats()).to_dict()
        ab = ab_map.get(cid)
        if ab is not None:
            opp_deltas = dict(ab.per_opponent_delta)
            pos_opps = [(oid, d) for oid, d in opp_deltas.items() if d > 0.005]
            top_oid, top_d = max(opp_deltas.items(), key=lambda kv: kv[1]) if opp_deltas else ("", None)
            pos_sum = sum(d for _, d in pos_opps)
            top_share = (top_d / pos_sum) if (top_d is not None and pos_sum > 1e-6) else 0.0
            if ab.delta_wr < -0.005 and (ab.z_score < -1.0 or ab.delta_wr < -0.02):
                role = "weak"
            elif (
                ab.delta_wr > 0.003
                and len(opp_deltas) >= 3
                and (len(pos_opps) == 1 or (top_share >= 0.70 and qty <= 2))
            ):
                role = "tech"
            elif ab.delta_wr > 0.003 or (qty >= 3 and ab.delta_wr >= -0.003):
                role = "core"
            else:
                role = "flex"
            positive_matchups = len(pos_opps)
            total_matchups = len(opp_deltas)
            top_matchup = (
                (opponent_names.get(top_oid, top_oid) if opponent_names else top_oid)
                if top_oid
                else ""
            )
            top_matchup_delta = top_d
        else:
            opp_deltas = {}
            role = "core" if qty >= 3 else "flex"
            positive_matchups = 0
            total_matchups = 0
            top_matchup = ""
            top_matchup_delta = None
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
                "role": role,
                "role_label_zh": _ROLE_LABELS_ZH[role],
                "positive_matchups": positive_matchups,
                "total_matchups": total_matchups,
                "top_matchup": top_matchup,
                "top_matchup_delta": top_matchup_delta,
                "per_opponent_delta": opp_deltas,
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


def build_opponent_strength_audit(
    champ_matchups: list[dict[str, Any]],
    human_matchups: list[dict[str, Any]] | None,
    opponents: list[MetaOpponent],
    adapters_dir: Path,
) -> dict[str, Any]:
    """Audit meta opponents for specialist adapter coverage and baseline strength warnings."""
    champ_by_id = {str(r.get("opponent_id", "")): r for r in champ_matchups}
    human_by_id = {str(r.get("opponent_id", "")): r for r in (human_matchups or [])}
    rows: list[dict[str, Any]] = []
    specialist_count = 0
    for opp in opponents:
        has_specialist = (adapters_dir / f"scorer-adapter-{opp.leader.lower()}.json").is_file()
        if has_specialist:
            specialist_count += 1
        c_row = champ_by_id.get(opp.id)
        h_row = human_by_id.get(opp.id)
        games = int(c_row.get("games", 0)) if c_row is not None else 0
        champ_wr = (
            float(c_row["win_rate"])
            if (c_row is not None and c_row.get("win_rate") is not None and games > 0)
            else None
        )
        h_games = int(h_row.get("games", 0)) if h_row is not None else 0
        human_wr = (
            float(h_row["win_rate"])
            if (h_row is not None and h_row.get("win_rate") is not None and h_games > 0)
            else None
        )
        if not has_specialist:
            status = "no_specialist"
        elif human_wr is not None and h_games >= 10 and human_wr > 0.78:
            status = "weak_opponent_warning"
        elif champ_wr is not None and games >= 10 and champ_wr < 0.42:
            status = "hard_matchup"
        else:
            status = "ok"
        rows.append(
            {
                "opponent_id": opp.id,
                "opponent_name": opp.name,
                "leader": opp.leader,
                "weight": float(opp.weight),
                "has_specialist": has_specialist,
                "champ_wr": champ_wr,
                "human_wr": human_wr,
                "games": games,
                "status": status,
            }
        )
    total_opponents = len(rows)
    return {
        "specialist_count": specialist_count,
        "total_opponents": total_opponents,
        "all_specialists": total_opponents > 0 and specialist_count == total_opponents,
        "rows": rows,
    }


def _extract_heldout_wr(summary: dict[str, Any]) -> float | None:
    if summary.get("heldout_wr") is not None:
        return float(summary["heldout_wr"])
    val = summary.get("validation")
    if isinstance(val, dict):
        champ = val.get("champion")
        if isinstance(champ, dict) and champ.get("weighted_wr") is not None:
            return float(champ["weighted_wr"])
    return None


def _extract_human_delta(summary: dict[str, Any]) -> float | None:
    vh = summary.get("vs_human_paired")
    if isinstance(vh, dict) and vh.get("delta_wr") is not None:
        return float(vh["delta_wr"])
    val = summary.get("validation")
    if isinstance(val, dict):
        vh = val.get("vs_human_paired")
        if isinstance(vh, dict) and vh.get("delta_wr") is not None:
            return float(vh["delta_wr"])
    return None


def _extract_blind_wr(summary: dict[str, Any]) -> float | None:
    tvb = summary.get("train_vs_blind")
    if isinstance(tvb, dict) and tvb.get("blind_wr") is not None:
        return float(tvb["blind_wr"])
    val = summary.get("validation")
    if isinstance(val, dict):
        val_tvb = val.get("train_vs_blind")
        if isinstance(val_tvb, dict) and val_tvb.get("blind_wr") is not None:
            return float(val_tvb["blind_wr"])
    if summary.get("blind_wr") is not None:
        return float(summary["blind_wr"])
    for key in ("blind_validation", "blind"):
        blk = summary.get(key)
        if isinstance(blk, dict):
            if blk.get("weighted_wr") is not None:
                return float(blk["weighted_wr"])
            champ = blk.get("champion")
            if isinstance(champ, dict) and champ.get("weighted_wr") is not None:
                return float(champ["weighted_wr"])
    if isinstance(val, dict):
        for key in ("blind_generalization", "blind_champion", "blind"):
            blk = val.get(key)
            if isinstance(blk, dict) and blk.get("weighted_wr") is not None:
                return float(blk["weighted_wr"])
    return None


def _extract_matchup_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows = summary.get("per_matchup")
    if isinstance(rows, list):
        return rows
    val = summary.get("validation")
    if isinstance(val, dict):
        champ = val.get("champion")
        if isinstance(champ, dict) and isinstance(champ.get("per_matchup"), list):
            return champ["per_matchup"]
    return []


def compare_run_summaries(
    summary_a: dict[str, Any],
    summary_b: dict[str, Any],
    catalog: CardCatalog,
) -> dict[str, Any]:
    """Compare two run summaries (deck diff, headline KPIs, and per-opponent deltas)."""
    cards_a = {str(k): int(v) for k, v in (summary_a.get("champion_cards") or {}).items() if int(v) > 0}
    cards_b = {str(k): int(v) for k, v in (summary_b.get("champion_cards") or {}).items() if int(v) > 0}
    all_ids = sorted(set(cards_a.keys()) | set(cards_b.keys()))
    shared_count = sum(min(cards_a.get(cid, 0), cards_b.get(cid, 0)) for cid in all_ids)

    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    changed: list[dict[str, Any]] = []
    for cid in all_ids:
        qa = cards_a.get(cid, 0)
        qb = cards_b.get(cid, 0)
        if qa == qb:
            continue
        info = catalog.get_card(cid)
        item = {
            "card_id": cid,
            "name": info.name if info else cid,
            "copies_a": qa,
            "copies_b": qb,
            "delta": qb - qa,
        }
        if qa == 0:
            added.append(item)
        elif qb == 0:
            removed.append(item)
        else:
            changed.append(item)
    added.sort(key=lambda x: (-x["delta"], x["card_id"]))
    removed.sort(key=lambda x: (x["delta"], x["card_id"]))
    changed.sort(key=lambda x: (-abs(x["delta"]), x["card_id"]))

    heldout_wr_a = _extract_heldout_wr(summary_a)
    heldout_wr_b = _extract_heldout_wr(summary_b)
    heldout_wr_delta = (
        heldout_wr_b - heldout_wr_a
        if (heldout_wr_a is not None and heldout_wr_b is not None)
        else None
    )

    m_a = {str(r.get("opponent_id", "")): r for r in _extract_matchup_rows(summary_a) if r.get("opponent_id")}
    m_b = {str(r.get("opponent_id", "")): r for r in _extract_matchup_rows(summary_b) if r.get("opponent_id")}
    matchup_deltas: list[dict[str, Any]] = []
    for oid in sorted(set(m_a.keys()) | set(m_b.keys())):
        row_a = m_a.get(oid)
        row_b = m_b.get(oid)
        wr_a = float(row_a["win_rate"]) if row_a is not None and row_a.get("win_rate") is not None else None
        wr_b = float(row_b["win_rate"]) if row_b is not None and row_b.get("win_rate") is not None else None
        delta_wr = (wr_b - wr_a) if (wr_a is not None and wr_b is not None) else None
        opp_name = str(
            (row_b or {}).get("opponent_name") or (row_a or {}).get("opponent_name") or oid
        )
        matchup_deltas.append(
            {
                "opponent_id": oid,
                "opponent_name": opp_name,
                "wr_a": wr_a,
                "wr_b": wr_b,
                "delta_wr": delta_wr,
            }
        )
    matchup_deltas.sort(
        key=lambda r: (-(abs(r["delta_wr"]) if r["delta_wr"] is not None else -1.0), r["opponent_id"])
    )

    return {
        "leader_a": summary_a.get("leader"),
        "leader_b": summary_b.get("leader"),
        "heldout_wr_a": heldout_wr_a,
        "heldout_wr_b": heldout_wr_b,
        "heldout_wr_delta": heldout_wr_delta,
        "human_delta_a": _extract_human_delta(summary_a),
        "human_delta_b": _extract_human_delta(summary_b),
        "unique_cards_a": len(cards_a),
        "unique_cards_b": len(cards_b),
        "blind_wr_a": _extract_blind_wr(summary_a),
        "blind_wr_b": _extract_blind_wr(summary_b),
        "shared_cards": shared_count,
        "overlap_pct": shared_count / 50.0,
        "added": added,
        "removed": removed,
        "changed": changed,
        "matchup_deltas": matchup_deltas,
    }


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
