"""Official OPCG Standard legality validator, card catalog, and deck representation.

Mirrors `open-optcg/packages/decks/src/legality.ts` exactly, including per-card
`copyLimit` (e.g. `OP18-093` Sleeptids allows up to 50 copies), `BANNED_CARDS`,
`BANNED_PAIRS`, Block rotation, Leader deckbuilding restrictions, and optional
user guardrails (`ConstraintsConfig`).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import ConstraintsConfig

DECK_SIZE = 50
_SIM_LINE_RE = re.compile(r"^\s*(\d+)\s*x?\s*([A-Z0-9]+-[A-Z0-9]+)\s*$", re.IGNORECASE)
_SET_PREFIX_RE = re.compile(r"^([A-Z]+)(\d*)-", re.IGNORECASE)


def parse_card_set(card_number: str) -> tuple[str, int | None, str]:
    """Parse ``(prefix, set_number, set_code)`` from a card number.

    Examples:
        - ``OP18-060`` -> ``("OP", 18, "OP18")``
        - ``EB05-010`` -> ``("EB", 5, "EB05")``
        - ``ST38-001`` -> ``("ST", 38, "ST38")``
        - ``P-116`` -> ``("P", None, "P")``
    """
    cn = card_number.strip().upper()
    m = _SET_PREFIX_RE.match(cn)
    if not m:
        return (cn, None, cn)
    prefix = m.group(1).upper()
    num_str = m.group(2)
    set_num = int(num_str) if num_str else None
    return (prefix, set_num, f"{prefix}{num_str}")


@dataclass(frozen=True)
class CardInfo:
    card_number: str
    name: str
    category: str
    cost: int | None
    power: int | None
    counter: int | None
    colors: tuple[str, ...]
    types: tuple[str, ...]
    attribute: str | None
    keywords: tuple[str, ...]
    don_requirement: int
    has_trigger: bool
    copy_limit: int
    standard_legal: bool
    standard_reason: str
    banned: bool
    event_restricted: bool
    deck_type_restriction: str
    deck_event_cost_limit: int | None
    deck_cost_limit: int | None

    @property
    def is_2k_counter(self) -> bool:
        return (self.counter or 0) >= 2000

    @property
    def is_non_counter(self) -> bool:
        return (self.counter or 0) == 0


@dataclass
class Deck:
    """50-card main deck paired with its Leader card number."""

    leader: str
    cards: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.leader = self.leader.strip().upper()
        self.cards = {
            k.strip().upper(): int(v)
            for k, v in sorted(self.cards.items())
            if int(v) > 0
        }

    def total_cards(self) -> int:
        return sum(self.cards.values())

    def fingerprint(self) -> str:
        body = ",".join(f"{k}:{v}" for k, v in sorted(self.cards.items()) if v > 0)
        return f"{self.leader}|{body}"

    def short_id(self) -> str:
        digest = hashlib.sha1(self.fingerprint().encode("utf-8")).hexdigest()[:10]
        return f"{self.leader}-{digest}"

    def expanded_cards(self) -> list[str]:
        out: list[str] = []
        for card_id, qty in sorted(self.cards.items()):
            out.extend([card_id] * qty)
        return out

    def to_deck_asset(self, seed_key: str | None = None) -> dict[str, Any]:
        """Serialize to Rust `open_optcg_compact::assets::DeckAsset` JSON shape."""
        return {
            "leader": self.leader,
            "cards": self.expanded_cards(),
            "seedKey": seed_key if seed_key is not None else self.leader,
            "counts": dict(self.cards),
        }

    def to_sim_text(self) -> str:
        """Export in standard OPTCGSim / Open OPTCG import text format."""
        lines = [f"1x{self.leader}"]
        for card_id, qty in sorted(self.cards.items()):
            if qty > 0:
                lines.append(f"{qty}x{card_id}")
        return "\n".join(lines) + "\n"

    @classmethod
    def from_sim_text(cls, text: str) -> Deck:
        leader: str | None = None
        cards: dict[str, int] = {}
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith(("#", "//")):
                continue
            m = _SIM_LINE_RE.match(line)
            if not m:
                raise ValueError(f"Unrecognized decklist line: {raw_line!r}")
            qty = int(m.group(1))
            card_id = m.group(2).upper()
            if leader is None and qty == 1:
                leader = card_id
            elif leader is None:
                raise ValueError(f"Expected leader line (1x<LEADER>) first, got: {raw_line!r}")
            else:
                cards[card_id] = cards.get(card_id, 0) + qty
        if leader is None:
            raise ValueError("Decklist text did not contain a leader line.")
        return cls(leader=leader, cards=cards)

    def copy(self) -> Deck:
        return Deck(leader=self.leader, cards=dict(self.cards))


class CardCatalog:
    """Loaded snapshot of open-optcg's card database, legality rules, and community lists."""

    def __init__(
        self,
        cards: dict[str, CardInfo],
        banned_cards: frozenset[str],
        banned_pairs: tuple[tuple[str, str], ...],
        community_decks_by_leader: dict[str, list[dict[str, Any]]],
        meta_shelf_decks: list[dict[str, Any]],
    ) -> None:
        self.cards = cards
        self.banned_cards = banned_cards
        self.banned_pairs = banned_pairs
        self.community_decks_by_leader = community_decks_by_leader
        self.meta_shelf_decks = meta_shelf_decks

    @classmethod
    def from_json(cls, path: Path) -> CardCatalog:
        raw = json.loads(path.read_text(encoding="utf-8"))
        cards: dict[str, CardInfo] = {}
        for cn, c in raw["cards"].items():
            cards[cn] = CardInfo(
                card_number=cn,
                name=str(c["name"]),
                category=str(c["category"]),
                cost=c.get("cost"),
                power=c.get("power"),
                counter=c.get("counter"),
                colors=tuple(c.get("colors") or ()),
                types=tuple(c.get("types") or ()),
                attribute=c.get("attribute"),
                keywords=tuple(c.get("keywords") or ()),
                don_requirement=int(c.get("donRequirement") or 0),
                has_trigger=bool(c.get("hasTrigger", False)),
                copy_limit=int(c.get("copyLimit", 4)),
                standard_legal=bool(c.get("standardLegal", False)),
                standard_reason=str(c.get("standardReason") or ""),
                banned=bool(c.get("banned", False)),
                event_restricted=bool(c.get("eventRestricted", False)),
                deck_type_restriction=str(c.get("deckTypeRestriction") or ""),
                deck_event_cost_limit=c.get("deckEventCostLimit"),
                deck_cost_limit=c.get("deckCostLimit"),
            )
        banned_cards = frozenset(raw.get("bannedCards") or ())
        banned_pairs = tuple((a, b) for a, b in (raw.get("bannedPairs") or ()))
        return cls(
            cards=cards,
            banned_cards=banned_cards,
            banned_pairs=banned_pairs,
            community_decks_by_leader=raw.get("communityDecksByLeader") or {},
            meta_shelf_decks=raw.get("metaShelfDecks") or [],
        )

    def get_card(self, card_id: str) -> CardInfo | None:
        return self.cards.get(card_id.strip().upper())

    def community_decks(self, leader_id: str) -> list[Deck]:
        entries = self.community_decks_by_leader.get(leader_id.strip().upper()) or []
        return [Deck(leader=leader_id, cards=e["cards"]) for e in entries]

    def default_community_deck(self, leader_id: str) -> Deck | None:
        entries = self.community_decks_by_leader.get(leader_id.strip().upper()) or []
        if not entries:
            return None
        for e in entries:
            if e.get("isDefault"):
                return Deck(leader=leader_id, cards=e["cards"])
        return Deck(leader=leader_id, cards=entries[0]["cards"])

    def deck_profile(self, deck: Deck) -> dict[str, Any]:
        """Compute cost curve, category counts, counter breakdown, and trigger count."""
        curve: dict[str, int] = {}
        categories: dict[str, int] = {}
        c2k = 0
        c1k = 0
        c0 = 0
        triggers = 0
        for cn, qty in deck.cards.items():
            info = self.cards.get(cn)
            if not info:
                continue
            cost_key = str(info.cost) if info.cost is not None else "none"
            curve[cost_key] = curve.get(cost_key, 0) + qty
            categories[info.category] = categories.get(info.category, 0) + qty
            ctr = info.counter or 0
            if ctr >= 2000:
                c2k += qty
            elif ctr >= 1000:
                c1k += qty
            else:
                c0 += qty
            if info.has_trigger:
                triggers += qty
        return {
            "total": deck.total_cards(),
            "unique_cards": len(deck.cards),
            "curve": dict(sorted(curve.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 99)),
            "categories": dict(sorted(categories.items())),
            "counter_2k": c2k,
            "counter_1k": c1k,
            "non_counter": c0,
            "triggers": triggers,
        }


class DeckValidator:
    """Validates decks against official format rules plus optional user guardrails."""

    def __init__(
        self,
        catalog: CardCatalog,
        constraints: ConstraintsConfig | None = None,
        format_name: str = "standard",
    ) -> None:
        self.catalog = catalog
        self.constraints = (constraints or ConstraintsConfig()).normalized()
        self.format_name = format_name.strip().lower()
        self._user_banned = frozenset(self.constraints.banned_cards)
        self._allowed_sets = frozenset(self.constraints.allowed_sets)

    def _check_set_constraints(self, card_number: str) -> str | None:
        prefix, set_num, set_code = parse_card_set(card_number)
        if self._allowed_sets and set_code not in self._allowed_sets:
            return (
                f"{card_number} (set {set_code}) is excluded by user allowed_sets."
            )
        if (
            self.constraints.max_set_number is not None
            and prefix == "OP"
            and set_num is not None
            and set_num > self.constraints.max_set_number
        ):
            return (
                f"{card_number} (set {set_code}) exceeds user "
                f"max_set_number={self.constraints.max_set_number}."
            )
        return None

    def _is_card_legal_for_leader(
        self,
        card: CardInfo,
        leader: CardInfo,
        check_user_constraints: bool = True,
    ) -> str | None:
        if card.card_number in self.catalog.banned_cards or card.banned:
            return f"{card.card_number} is currently banned from official decks."
        if check_user_constraints:
            if card.card_number in self._user_banned:
                return f"{card.card_number} is excluded by user banned_cards."
            set_err = self._check_set_constraints(card.card_number)
            if set_err is not None:
                return set_err
        if card.card_number.upper().startswith("FIX-") or "Fixture" in card.types:
            return f"{card.card_number} is a synthetic fixture card and cannot be in playable decks."
        if card.category == "leader":
            return f"{card.card_number} is a Leader card and cannot be in the main deck."
        if card.event_restricted:
            return f"{card.card_number} is event-restricted."
        if self.format_name == "standard" and not card.standard_legal:
            return f"{card.card_number} is not legal in Standard: {card.standard_reason}."
        if leader.colors and card.colors and not any(c in leader.colors for c in card.colors):
            return (
                f"{card.card_number} ({'/'.join(card.colors)}) does not match "
                f"Leader {leader.card_number} ({'/'.join(leader.colors)})."
            )
        if leader.deck_type_restriction and leader.deck_type_restriction not in card.types:
            return (
                f"{card.card_number} is not a {{{leader.deck_type_restriction}}} type card "
                f"required by {leader.card_number}."
            )
        if (
            leader.deck_event_cost_limit is not None
            and card.category == "event"
            and (card.cost or 0) >= leader.deck_event_cost_limit
        ):
            return (
                f"{card.card_number} is an Event with cost {card.cost}, barred by "
                f"{leader.card_number} (>= {leader.deck_event_cost_limit})."
            )
        if (
            leader.deck_cost_limit is not None
            and (card.cost or 0) >= leader.deck_cost_limit
        ):
            return (
                f"{card.card_number} has cost {card.cost}, barred by "
                f"{leader.card_number} (>= {leader.deck_cost_limit})."
            )
        return None

    def legal_pool(self, leader_id: str) -> list[CardInfo]:
        """Return every legal main-deck card for `leader_id` in the configured format."""
        leader = self.catalog.get_card(leader_id)
        if leader is None or leader.category != "leader":
            raise ValueError(f"Unknown or non-leader card: {leader_id}")
        out: list[CardInfo] = []
        for card in self.catalog.cards.values():
            if self._is_card_legal_for_leader(card, leader) is None:
                out.append(card)
        out.sort(key=lambda c: c.card_number)
        return out

    def banned_partner_map(self) -> dict[str, set[str]]:
        partners: dict[str, set[str]] = {}
        for a, b in self.catalog.banned_pairs:
            partners.setdefault(a, set()).add(b)
            partners.setdefault(b, set()).add(a)
        return partners

    def validate(self, deck: Deck, check_user_constraints: bool = True) -> list[str]:
        """Return list of human-readable error strings (empty list means valid)."""
        errors: list[str] = []
        leader = self.catalog.get_card(deck.leader)
        if leader is None or leader.category != "leader":
            errors.append(f"Choose one supported Leader card (got {deck.leader}).")
            return errors
        if leader.card_number in self.catalog.banned_cards or leader.banned:
            errors.append(f"{leader.card_number} is currently banned from official decks.")
        elif leader.card_number.upper().startswith("FIX-") or "Fixture" in leader.types:
            errors.append(
                f"{leader.card_number} is a synthetic fixture card and cannot be in playable decks."
            )
        elif leader.event_restricted:
            errors.append(f"{leader.card_number} is event-restricted.")
        elif self.format_name == "standard" and not leader.standard_legal:
            errors.append(
                f"{leader.card_number} is not legal in Standard: {leader.standard_reason}."
            )

        card_count = 0
        count_2k = 0
        count_non_counter = 0
        for card_id, qty in deck.cards.items():
            card_count += qty
            card = self.catalog.get_card(card_id)
            if card is None:
                errors.append(f"{card_id} is not a known card.")
                continue
            reason = self._is_card_legal_for_leader(
                card, leader, check_user_constraints=check_user_constraints
            )
            if reason is not None:
                errors.append(reason)
            if not isinstance(qty, int) or qty < 1:
                errors.append(f"{card_id} must have a positive integer quantity.")
            elif qty > card.copy_limit:
                errors.append(f"{card_id} allows at most {card.copy_limit} copies (got {qty}).")
            if card.is_2k_counter:
                count_2k += qty
            if card.is_non_counter:
                count_non_counter += qty

        has_card = lambda cn: cn == deck.leader or deck.cards.get(cn, 0) > 0
        for first, second in self.catalog.banned_pairs:
            if has_card(first) and has_card(second):
                errors.append(f"{first} and {second} cannot be included in the same deck.")

        if card_count != DECK_SIZE:
            errors.insert(0, f"The deck must contain exactly {DECK_SIZE} cards (currently {card_count}).")

        if check_user_constraints:
            for req_id, min_qty in self.constraints.locked_cards.items():
                have = deck.cards.get(req_id, 0)
                if have < min_qty:
                    errors.append(
                        f"Locked card {req_id} requires at least {min_qty} copies (got {have})."
                    )
            if (
                self.constraints.min_2k_counters is not None
                and count_2k < self.constraints.min_2k_counters
            ):
                errors.append(
                    f"Deck has {count_2k} 2000-counter cards (< min_2k_counters={self.constraints.min_2k_counters})."
                )
            if (
                self.constraints.max_non_counters is not None
                and count_non_counter > self.constraints.max_non_counters
            ):
                errors.append(
                    f"Deck has {count_non_counter} non-counter cards (> max_non_counters={self.constraints.max_non_counters})."
                )
            if (
                self.constraints.max_unique_cards is not None
                and len(deck.cards) > self.constraints.max_unique_cards
            ):
                errors.append(
                    f"Deck has {len(deck.cards)} unique cards (> max_unique_cards={self.constraints.max_unique_cards})."
                )
            if (
                self.constraints.min_copies_per_card is not None
                and self.constraints.min_copies_per_card > 1
            ):
                min_c = self.constraints.min_copies_per_card
                for cid, qty in sorted(deck.cards.items()):
                    if cid in self.constraints.locked_cards:
                        continue
                    info = self.catalog.get_card(cid)
                    eff_min = min(min_c, info.copy_limit if info is not None else min_c)
                    if qty < eff_min:
                        errors.append(
                            f"{cid} has {qty} copies (< min_copies_per_card={eff_min})."
                        )
        return errors

    def _can_add_card(self, leader_id: str, counts: dict[str, int], card_id: str) -> bool:
        partners = self.banned_partner_map()
        blocked = partners.get(card_id)
        if blocked:
            if leader_id in blocked:
                return False
            if any(counts.get(p, 0) > 0 for p in blocked):
                return False
        info = self.catalog.get_card(card_id)
        if info is None:
            return False
        return counts.get(card_id, 0) < info.copy_limit

    def repair(
        self,
        leader_id: str,
        raw_counts: dict[str, int],
        rng: random.Random,
        pool: list[CardInfo] | None = None,
        card_weights: dict[str, float] | None = None,
    ) -> Deck:
        """Repair any candidate counts dict into a strictly legal 50-card Deck."""
        leader = self.catalog.get_card(leader_id)
        if leader is None:
            raise ValueError(f"Unknown leader: {leader_id}")
        pool_cards = pool if pool is not None else self.legal_pool(leader_id)
        pool_ids = {c.card_number for c in pool_cards}
        partners = self.banned_partner_map()
        max_uniq = self.constraints.max_unique_cards
        min_c = (
            self.constraints.min_copies_per_card
            if self.constraints.min_copies_per_card and self.constraints.min_copies_per_card > 1
            else None
        )

        def _eff_min(cn: str) -> int:
            if min_c is None:
                return 1
            return min(min_c, self.catalog.cards[cn].copy_limit)

        def _locked_floor(cn: str) -> int:
            return self.constraints.locked_cards.get(cn, 0)

        counts: dict[str, int] = {}
        # 1. Start with locked cards and validate upfront feasibility
        for req_id, req_qty in self.constraints.locked_cards.items():
            if req_id not in pool_ids:
                raise ValueError(f"Locked card {req_id} is not legal for {leader_id}")
            card = self.catalog.cards[req_id]
            if req_qty > card.copy_limit:
                raise ValueError(
                    f"Locked card {req_id} requests {req_qty} copies, exceeding "
                    f"copy_limit={card.copy_limit}."
                )
            blocked = partners.get(req_id, set())
            if leader_id in blocked:
                raise ValueError(
                    f"Locked card {req_id} conflicts with leader {leader_id} (banned pair)."
                )
            conflict = next((p for p in blocked if p in counts), None)
            if conflict is not None:
                raise ValueError(
                    f"Locked cards {req_id} and {conflict} cannot be included in the "
                    "same deck (banned pair)."
                )
            if req_qty > 0:
                counts[req_id] = req_qty

        locked_sum = sum(counts.values())
        if locked_sum > DECK_SIZE:
            raise ValueError(
                f"Locked cards exceed {DECK_SIZE} cards ({locked_sum}) for {leader_id}"
            )

        raw_min_c = self.constraints.min_copies_per_card
        if raw_min_c is not None and raw_min_c >= 4:
            if raw_min_c > 4:
                raise ValueError(
                    f"min_copies_per_card={raw_min_c} is infeasible (exceeds standard 4-copy limit)."
                )
            rem_locked = DECK_SIZE - locked_sum
            has_unlocked_non4 = any(
                c.copy_limit != 4
                for c in pool_cards
                if c.card_number not in self.constraints.locked_cards
            )
            locked_headroom = sum(
                max(0, self.catalog.cards[cn].copy_limit - qty)
                for cn, qty in counts.items()
            )
            if rem_locked % 4 != 0 and not has_unlocked_non4 and locked_headroom < (rem_locked % 4):
                raise ValueError(
                    "min_copies_per_card=4 is mathematically infeasible for a 50-card deck "
                    "without cards having copy_limit != 4 (50 % 4 = 2). "
                    "Use min_copies_per_card <= 3."
                )

        # 2. Copy legal counts respecting copy_limit & banned pairs
        for cn, qty in sorted(raw_counts.items()):
            if qty <= 0 or cn not in pool_ids:
                continue
            blocked = partners.get(cn, set())
            if leader_id in blocked or any(counts.get(p, 0) > 0 for p in blocked):
                continue
            info = self.catalog.cards[cn]
            base = counts.get(cn, 0)
            counts[cn] = min(max(base, qty), info.copy_limit)

        # 2b. Apply max_unique_cards upfront by dropping lowest-count unlocked cards
        if max_uniq is not None and len(counts) > max_uniq:
            preserve_2k = self.constraints.min_2k_counters is not None
            droppable = sorted(
                (cn for cn in counts if cn not in self.constraints.locked_cards),
                key=lambda cn: (
                    (1 if preserve_2k and self.catalog.cards[cn].is_2k_counter else 0),
                    counts[cn],
                    float(card_weights.get(cn, 0.5)) if card_weights else rng.random(),
                    cn,
                ),
            )
            for cn in droppable:
                if len(counts) <= max_uniq:
                    break
                counts.pop(cn, None)

        # 2c. Promote or drop unlocked cards below min_copies_per_card
        if min_c is not None:
            for cn in list(counts.keys()):
                if cn in self.constraints.locked_cards:
                    continue
                em = _eff_min(cn)
                if 0 < counts[cn] < em:
                    if sum(counts.values()) + (em - counts[cn]) <= DECK_SIZE or rng.random() < 0.5:
                        counts[cn] = em
                    else:
                        del counts[cn]

        # 3. Ensure optional min_2k_counters / max_non_counters feasibility before final fill
        def _count_2k() -> int:
            return sum(q for cn, q in counts.items() if self.catalog.cards[cn].is_2k_counter)

        def _count_non_ctr() -> int:
            return sum(q for cn, q in counts.items() if self.catalog.cards[cn].is_non_counter)

        def _pick_weighted(candidates: list[CardInfo]) -> CardInfo:
            if not card_weights:
                return rng.choice(candidates)
            ws = [max(0.05, float(card_weights.get(c.card_number, 0.5))) for c in candidates]
            return rng.choices(candidates, weights=ws, k=1)[0]

        def _pick_trim_candidate(cands: list[str]) -> str:
            if card_weights:
                inv_ws = [1.0 / max(0.05, float(card_weights.get(cn, 0.5))) for cn in cands]
                return rng.choices(cands, weights=inv_ws, k=1)[0]
            return rng.choice(cands)

        def _enforce_min_2k(max_iters: int = 500) -> None:
            if self.constraints.min_2k_counters is None:
                return
            target_2k = self.constraints.min_2k_counters
            pool_2k = [c for c in pool_cards if c.is_2k_counter]
            iters = 0
            while _count_2k() < target_2k and iters < max_iters:
                iters += 1
                need_2k = target_2k - _count_2k()
                allow_new = max_uniq is None or len(counts) < max_uniq
                avail_2k = [
                    c
                    for c in pool_2k
                    if self._can_add_card(leader_id, counts, c.card_number)
                    and (
                        c.card_number in counts
                        or (allow_new and c.copy_limit >= _eff_min(c.card_number))
                    )
                ]
                if not avail_2k:
                    if not allow_new:
                        drop_non2k = [
                            cn
                            for cn in counts
                            if cn not in self.constraints.locked_cards
                            and not self.catalog.cards[cn].is_2k_counter
                        ]
                        if drop_non2k:
                            drop = _pick_trim_candidate(drop_non2k)
                            del counts[drop]
                            continue
                    break
                add_c = _pick_weighted(avail_2k)
                cur = counts.get(add_c.card_number, 0)
                min_add = _eff_min(add_c.card_number) if cur == 0 else 1
                max_add = add_c.copy_limit - cur
                if max_add < min_add:
                    continue
                add_n = min(max_add, max(min_add, min(4, need_2k)))

                while sum(counts.values()) + add_n > DECK_SIZE:
                    if min_c is not None:
                        above_min = [
                            cn
                            for cn, q in counts.items()
                            if not self.catalog.cards[cn].is_2k_counter
                            and cn != add_c.card_number
                            and q > max(_locked_floor(cn), _eff_min(cn))
                        ]
                        if above_min:
                            drop = _pick_trim_candidate(above_min)
                            counts[drop] -= 1
                            continue
                        drop_full = [
                            cn
                            for cn in counts
                            if not self.catalog.cards[cn].is_2k_counter
                            and cn != add_c.card_number
                            and cn not in self.constraints.locked_cards
                        ]
                        if drop_full:
                            drop = _pick_trim_candidate(drop_full)
                            del counts[drop]
                            continue
                    reducible = [
                        cn
                        for cn, q in counts.items()
                        if not self.catalog.cards[cn].is_2k_counter
                        and cn != add_c.card_number
                        and q > _locked_floor(cn)
                    ]
                    if reducible:
                        drop = _pick_trim_candidate(reducible)
                        counts[drop] -= 1
                        if counts[drop] <= 0:
                            del counts[drop]
                        continue
                    break

                total_now = sum(counts.values())
                if total_now + add_n <= DECK_SIZE:
                    counts[add_c.card_number] = cur + add_n
                elif total_now + min_add <= DECK_SIZE:
                    counts[add_c.card_number] = cur + min(add_n, DECK_SIZE - total_now)
                else:
                    break

        # Trim non-counters if exceeding max_non_counters
        if self.constraints.max_non_counters is not None:
            while _count_non_ctr() > self.constraints.max_non_counters:
                above_min = [
                    cn
                    for cn, q in counts.items()
                    if self.catalog.cards[cn].is_non_counter
                    and q > max(_locked_floor(cn), _eff_min(cn))
                ]
                droppable_full = [
                    cn
                    for cn, q in counts.items()
                    if self.catalog.cards[cn].is_non_counter
                    and cn not in self.constraints.locked_cards
                    and q <= _eff_min(cn)
                ]
                reducible = [
                    cn
                    for cn, q in counts.items()
                    if self.catalog.cards[cn].is_non_counter and q > _locked_floor(cn)
                ]
                if min_c is not None and above_min:
                    pick = rng.choice(above_min)
                    counts[pick] -= 1
                elif min_c is not None and droppable_full:
                    pick = rng.choice(droppable_full)
                    del counts[pick]
                elif reducible:
                    pick = rng.choice(reducible)
                    counts[pick] -= 1
                    if counts[pick] <= 0:
                        del counts[pick]
                else:
                    break

        # Trim down if total > 50 (respecting min_copies_per_card whenever possible)
        while sum(counts.values()) > DECK_SIZE:
            reducible = [cn for cn, q in counts.items() if q > _locked_floor(cn)]
            if not reducible:
                raise ValueError(f"Locked cards exceed {DECK_SIZE} cards for {leader_id}")
            if min_c is not None:
                above_min = [cn for cn in reducible if counts[cn] > max(_locked_floor(cn), _eff_min(cn))]
                if above_min:
                    pick = _pick_trim_candidate(above_min)
                    counts[pick] -= 1
                    continue
                droppable_unlocked = [
                    cn for cn in reducible if cn not in self.constraints.locked_cards
                ]
                if droppable_unlocked:
                    pick = _pick_trim_candidate(droppable_unlocked)
                    del counts[pick]
                    continue
            pick = _pick_trim_candidate(reducible)
            counts[pick] -= 1
            if counts[pick] <= 0:
                del counts[pick]

        # Enforce min_2k_counters by adding (or swapping out non-2k unlocked cards)
        _enforce_min_2k()

        # Re-normalize min_copies_per_card after swaps if any unlocked card dipped below eff_min
        def _normalize_min_copies() -> None:
            if min_c is None:
                return
            for cn in list(counts.keys()):
                if cn in self.constraints.locked_cards:
                    continue
                em = _eff_min(cn)
                if 0 < counts[cn] < em:
                    if (
                        self.constraints.min_2k_counters is not None
                        and self.catalog.cards[cn].is_2k_counter
                        and _count_2k() - counts[cn] < self.constraints.min_2k_counters
                    ):
                        need = em - counts[cn]
                        while sum(counts.values()) + need > DECK_SIZE:
                            cands = [
                                x
                                for x, q in counts.items()
                                if x != cn
                                and not self.catalog.cards[x].is_2k_counter
                                and q > max(_locked_floor(x), _eff_min(x))
                            ]
                            if cands:
                                drop = _pick_trim_candidate(cands)
                                counts[drop] -= 1
                                continue
                            cands = [
                                x
                                for x in counts
                                if x != cn
                                and not self.catalog.cards[x].is_2k_counter
                                and x not in self.constraints.locked_cards
                            ]
                            if cands:
                                del counts[_pick_trim_candidate(cands)]
                                continue
                            cands = [
                                x
                                for x, q in counts.items()
                                if x != cn
                                and not self.catalog.cards[x].is_2k_counter
                                and q > _locked_floor(x)
                            ]
                            if not cands:
                                break
                            drop = _pick_trim_candidate(cands)
                            counts[drop] -= 1
                            if counts[drop] <= 0:
                                del counts[drop]
                        if sum(counts.values()) + need <= DECK_SIZE:
                            counts[cn] = em
                            continue
                    del counts[cn]

        _normalize_min_copies()
        if (
            self.constraints.min_2k_counters is not None
            and _count_2k() < self.constraints.min_2k_counters
        ):
            _enforce_min_2k()

        # Fill up to exact 50 cards honoring max_unique_cards, max_non_counters, & min_copies_per_card
        attempts = 0
        while sum(counts.values()) < DECK_SIZE:
            attempts += 1
            if attempts > 5000:
                raise RuntimeError(f"Failed to fill legal 50-card deck for {leader_id}")
            rem = DECK_SIZE - sum(counts.values())
            non_ctr_rem = (
                self.constraints.max_non_counters - _count_non_ctr()
                if self.constraints.max_non_counters is not None
                else DECK_SIZE
            )
            allow_new = max_uniq is None or len(counts) < max_uniq
            existing_avail = [
                c
                for c in pool_cards
                if c.card_number in counts
                and self._can_add_card(leader_id, counts, c.card_number)
                and (not c.is_non_counter or non_ctr_rem >= 1)
            ]
            new_avail = (
                [
                    c
                    for c in pool_cards
                    if c.card_number not in counts
                    and self._can_add_card(leader_id, counts, c.card_number)
                    and (not c.is_non_counter or non_ctr_rem >= _eff_min(c.card_number))
                    and (min_c is None or rem >= _eff_min(c.card_number))
                ]
                if allow_new
                else []
            )
            avail = existing_avail + new_avail
            if not avail:
                if (
                    min_c is not None
                    or max_uniq is not None
                    or self.constraints.max_non_counters is not None
                ):
                    unlocked = [cn for cn in counts if cn not in self.constraints.locked_cards]
                    if unlocked:
                        safe = unlocked
                        if self.constraints.min_2k_counters is not None:
                            cur_2k = _count_2k()
                            non_breaking = [
                                cn
                                for cn in unlocked
                                if not self.catalog.cards[cn].is_2k_counter
                                or cur_2k - counts[cn] >= self.constraints.min_2k_counters
                            ]
                            if non_breaking:
                                safe = non_breaking

                        drop: str | None = None
                        if non_ctr_rem <= 0:
                            nc_cands = [
                                cn for cn in safe if self.catalog.cards[cn].is_non_counter
                            ]
                            if nc_cands:
                                nc_non2k = [
                                    cn
                                    for cn in nc_cands
                                    if not self.catalog.cards[cn].is_2k_counter
                                ]
                                drop = rng.choice(nc_non2k or nc_cands)

                        if drop is None and max_uniq is not None and len(counts) >= max_uniq:
                            non2k_safe = [
                                cn for cn in safe if not self.catalog.cards[cn].is_2k_counter
                            ]
                            pool_drop = list(non2k_safe or safe)
                            pool_drop.sort(
                                key=lambda cn: (
                                    self.catalog.cards[cn].copy_limit,
                                    self.catalog.cards[cn].copy_limit - counts[cn],
                                    rng.random(),
                                )
                            )
                            drop = pool_drop[0]

                        if drop is None:
                            drop = rng.choice(safe)

                        del counts[drop]
                        if (
                            self.constraints.min_2k_counters is not None
                            and _count_2k() < self.constraints.min_2k_counters
                        ):
                            _enforce_min_2k()
                        continue
                raise RuntimeError(f"No legal cards left to fill deck for {leader_id}")
            pick = _pick_weighted(avail)
            cur = counts.get(pick.card_number, 0)
            room = min(rem, pick.copy_limit - cur)
            if pick.is_non_counter and self.constraints.max_non_counters is not None:
                room = min(room, non_ctr_rem)
            min_chunk = _eff_min(pick.card_number) if cur == 0 else 1
            max_chunk = min(room, 4)
            if min_chunk > room:
                continue
            if max_chunk < min_chunk:
                add_n = min_chunk
            else:
                add_n = rng.randint(min_chunk, max_chunk)
            counts[pick.card_number] = cur + add_n

        deck = Deck(leader=leader_id, cards=counts)
        errs = self.validate(deck)
        if errs:
            raise RuntimeError(f"Deck repair produced invalid deck for {leader_id}: {errs}")
        return deck

    def sample_random_deck(
        self,
        leader_id: str,
        rng: random.Random,
        pool: list[CardInfo] | None = None,
        card_weights: dict[str, float] | None = None,
        prefer_playsets: bool = True,
    ) -> Deck:
        """Sample a diverse, strictly legal 50-card deck."""
        pool_cards = pool if pool is not None else self.legal_pool(leader_id)
        max_uniq = self.constraints.max_unique_cards
        min_c = (
            self.constraints.min_copies_per_card
            if self.constraints.min_copies_per_card and self.constraints.min_copies_per_card > 1
            else None
        )
        raw: dict[str, int] = {}
        # Optionally bias card concentration so decks span both tight playsets and toolboxes
        if prefer_playsets:
            n_slots = rng.randint(12, 18)
            if max_uniq is not None:
                n_slots = min(n_slots, max_uniq)
            shuffled = list(pool_cards)
            if card_weights:
                ws = [max(0.05, float(card_weights.get(c.card_number, 0.5))) for c in shuffled]
                chosen: list[CardInfo] = []
                used: set[str] = set()
                for _ in range(min(n_slots * 2, len(shuffled))):
                    if len(chosen) >= n_slots:
                        break
                    c = rng.choices(shuffled, weights=ws, k=1)[0]
                    if c.card_number not in used:
                        used.add(c.card_number)
                        chosen.append(c)
            else:
                rng.shuffle(shuffled)
                chosen = shuffled[:n_slots]
            for c in chosen:
                lo = min(min_c, c.copy_limit) if min_c is not None else 1
                hi = max(lo, min(c.copy_limit, 4))
                qty = rng.randint(lo, hi)
                # Occasionally allow >4 copies when card.copy_limit > 4
                if c.copy_limit > 4 and rng.random() < 0.25:
                    qty = rng.randint(5, min(c.copy_limit, 12))
                raw[c.card_number] = qty
        return self.repair(leader_id, raw, rng, pool=pool_cards, card_weights=card_weights)
