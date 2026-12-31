"""Diverse multi-variant opponent pool selection and train/blind splitting."""

from __future__ import annotations

from typing import Any

from .config import MetaOpponent
from .legality import CardCatalog


def _normalize_counts(cards: dict[str, int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for card_id, qty in cards.items():
        q = int(qty)
        if q > 0:
            key = str(card_id).strip().upper()
            out[key] = out.get(key, 0) + q
    return out


def deck_l1_distance(cards_a: dict[str, int], cards_b: dict[str, int]) -> int:
    """Return L1 distance (sum of |qty_a - qty_b|) across the union of card IDs."""
    norm_a = _normalize_counts(cards_a)
    norm_b = _normalize_counts(cards_b)
    all_ids = norm_a.keys() | norm_b.keys()
    return sum(abs(norm_a.get(cid, 0) - norm_b.get(cid, 0)) for cid in all_ids)


def select_diverse_decks(decks: list[dict[str, int]], k: int) -> list[int]:
    """Deterministic farthest-point selection starting from index 0.

    Returns up to ``k`` indices maximizing minimum L1 distance to the already
    chosen set; ties break by lower index.
    """
    n = len(decks)
    if n == 0 or k <= 0:
        return []
    limit = min(k, n)
    chosen = [0]
    if limit == 1:
        return chosen

    norm_decks = [_normalize_counts(d) for d in decks]
    min_dists = [deck_l1_distance(norm_decks[0], norm_decks[i]) for i in range(n)]
    chosen_set = {0}

    for _ in range(limit - 1):
        best_idx = -1
        best_dist = -1
        for idx in range(n):
            if idx in chosen_set:
                continue
            d = min_dists[idx]
            if d > best_dist:
                best_dist = d
                best_idx = idx
        if best_idx < 0:
            break
        chosen.append(best_idx)
        chosen_set.add(best_idx)
        pivot = norm_decks[best_idx]
        for idx in range(n):
            if idx in chosen_set:
                continue
            d = deck_l1_distance(pivot, norm_decks[idx])
            min_dists[idx] = min(min_dists[idx], d)

    return chosen


def _entry_to_variant(entry: dict[str, Any], leader_id: str, fallback_idx: int) -> dict[str, Any]:
    cards = _normalize_counts(entry.get("cards") or {})
    entry_id = str(entry.get("id") or f"{leader_id}#{fallback_idx}")
    raw_label = entry.get("label") or entry.get("name")
    if raw_label:
        label = str(raw_label)
    elif entry.get("isDefault"):
        label = f"{entry_id} (default)"
    else:
        label = entry_id
    return {
        "id": entry_id,
        "label": label,
        "cards": cards,
        "card_count": sum(cards.values()),
    }


def _ordered_catalog_entries(catalog: CardCatalog, leader_id: str) -> list[dict[str, Any]]:
    raw_entries = catalog.community_decks_by_leader.get(leader_id) or []
    valid = [e for e in raw_entries if isinstance(e, dict) and isinstance(e.get("cards"), dict)]
    defaults = [e for e in valid if e.get("isDefault")]
    others = [e for e in valid if not e.get("isDefault")]
    return defaults + others


def select_leader_variants(
    catalog: CardCatalog,
    leader_id: str,
    *,
    train_k: int = 4,
    blind_k: int = 3,
    train_ratio: float = 0.7,
) -> dict[str, Any]:
    """Split a leader's community lists into disjoint train/blind pools and pick diverse subsets."""
    lid = leader_id.strip().upper()
    ordered = _ordered_catalog_entries(catalog, lid)
    total = len(ordered)
    if total == 0:
        return {
            "leader": lid,
            "total_lists": 0,
            "blind_is_disjoint": False,
            "train_variants": [],
            "blind_variants": [],
        }

    if total == 1:
        v0_train = _entry_to_variant(ordered[0], lid, 0)
        v0_blind = _entry_to_variant(ordered[0], lid, 0)
        return {
            "leader": lid,
            "total_lists": 1,
            "blind_is_disjoint": False,
            "train_variants": [v0_train] if train_k > 0 else [],
            "blind_variants": [v0_blind] if blind_k > 0 else [],
        }

    split_idx = max(1, min(total - 1, round(total * train_ratio)))
    train_pool = ordered[:split_idx]
    blind_pool = ordered[split_idx:]

    train_indices = select_diverse_decks([e["cards"] for e in train_pool], train_k)
    blind_indices = select_diverse_decks([e["cards"] for e in blind_pool], blind_k)

    train_variants = [_entry_to_variant(train_pool[i], lid, i) for i in train_indices]
    blind_variants = [_entry_to_variant(blind_pool[i], lid, split_idx + i) for i in blind_indices]
    return {
        "leader": lid,
        "total_lists": total,
        "blind_is_disjoint": True,
        "train_variants": train_variants,
        "blind_variants": blind_variants,
    }


def _matches_catalog_deck_id(opp_id: str, leader_id: str, entries: list[dict[str, Any]]) -> bool:
    if not entries:
        return False
    oid = opp_id.strip().upper()
    lid = leader_id.strip().upper()
    for entry in entries:
        eid = str(entry.get("id") or "").strip().upper()
        if eid and (oid == eid or oid.startswith(f"{eid}:") or eid.startswith(f"{oid}#")):
            return True
    return oid.startswith(f"{lid}#")


def _copy_meta_opponent(
    opp: MetaOpponent,
    *,
    variant_decks: list[dict[str, int]] | None,
    variant_labels: list[str] | None,
    blind_variant_decks: list[dict[str, int]] | None,
    blind_variant_labels: list[str] | None,
) -> MetaOpponent:
    return MetaOpponent(
        id=opp.id,
        name=opp.name,
        leader=opp.leader,
        weight=opp.weight,
        cards=dict(opp.cards) if opp.cards is not None else None,
        is_mirror=opp.is_mirror,
        variant_decks=[dict(d) for d in variant_decks] if variant_decks else None,
        variant_labels=list(variant_labels) if variant_labels else None,
        blind_variant_decks=[dict(d) for d in blind_variant_decks] if blind_variant_decks else None,
        blind_variant_labels=list(blind_variant_labels) if blind_variant_labels else None,
    )


def enrich_meta_opponents_with_variants(
    opponents: list[MetaOpponent],
    catalog: CardCatalog,
    *,
    train_k: int = 4,
    blind_k: int = 3,
) -> list[MetaOpponent]:
    """Populate train and blind variant pools on ``MetaOpponent`` entries without explicit ones."""
    enriched: list[MetaOpponent] = []
    for opp in opponents:
        if opp.variant_decks:
            enriched.append(
                _copy_meta_opponent(
                    opp,
                    variant_decks=opp.variant_decks,
                    variant_labels=opp.variant_labels,
                    blind_variant_decks=opp.blind_variant_decks,
                    blind_variant_labels=opp.blind_variant_labels,
                )
            )
            continue

        lid = opp.leader.strip().upper()
        entries = _ordered_catalog_entries(catalog, lid)

        if opp.is_mirror:
            sel = select_leader_variants(catalog, lid, train_k=train_k, blind_k=blind_k)
            if opp.cards is not None:
                anchor = _normalize_counts(opp.cards)
                train_decks: list[dict[str, int]] = [anchor]
                train_labels: list[str] = [f"{opp.id} (anchor)"]
                seen = {tuple(sorted(anchor.items()))}
                for v in sel["train_variants"]:
                    if len(train_decks) >= max(1, train_k):
                        break
                    fp = tuple(sorted(v["cards"].items()))
                    if fp in seen:
                        continue
                    seen.add(fp)
                    train_decks.append(dict(v["cards"]))
                    train_labels.append(v["label"])

                if sel["blind_is_disjoint"] and sel["blind_variants"]:
                    anchor_fp = tuple(sorted(anchor.items()))
                    non_anchor = [
                        v
                        for v in sel["blind_variants"]
                        if tuple(sorted(v["cards"].items())) != anchor_fp
                    ]
                    chosen_blind = non_anchor if non_anchor else sel["blind_variants"]
                    blind_decks = [dict(v["cards"]) for v in chosen_blind]
                    blind_labels = [v["label"] for v in chosen_blind]
                else:
                    blind_decks = [dict(anchor)]
                    blind_labels = [f"{opp.id} (anchor)"]
            else:
                train_decks = [dict(v["cards"]) for v in sel["train_variants"]]
                train_labels = [v["label"] for v in sel["train_variants"]]
                blind_decks = [dict(v["cards"]) for v in sel["blind_variants"]]
                blind_labels = [v["label"] for v in sel["blind_variants"]]

            enriched.append(
                _copy_meta_opponent(
                    opp,
                    variant_decks=train_decks or None,
                    variant_labels=train_labels or None,
                    blind_variant_decks=blind_decks or None,
                    blind_variant_labels=blind_labels or None,
                )
            )
            continue

        if opp.cards is not None and not _matches_catalog_deck_id(opp.id, lid, entries):
            single = _normalize_counts(opp.cards)
            label = opp.name or opp.id
            enriched.append(
                _copy_meta_opponent(
                    opp,
                    variant_decks=[single],
                    variant_labels=[label],
                    blind_variant_decks=[dict(single)],
                    blind_variant_labels=[label],
                )
            )
            continue

        if entries:
            sel = select_leader_variants(catalog, lid, train_k=train_k, blind_k=blind_k)
            train_decks = [dict(v["cards"]) for v in sel["train_variants"]]
            train_labels = [v["label"] for v in sel["train_variants"]]
            blind_decks = [dict(v["cards"]) for v in sel["blind_variants"]]
            blind_labels = [v["label"] for v in sel["blind_variants"]]
            enriched.append(
                _copy_meta_opponent(
                    opp,
                    variant_decks=train_decks or None,
                    variant_labels=train_labels or None,
                    blind_variant_decks=blind_decks or None,
                    blind_variant_labels=blind_labels or None,
                )
            )
            continue

        enriched.append(
            _copy_meta_opponent(
                opp,
                variant_decks=None,
                variant_labels=None,
                blind_variant_decks=opp.blind_variant_decks,
                blind_variant_labels=opp.blind_variant_labels,
            )
        )
    return enriched
