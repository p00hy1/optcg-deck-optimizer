"""Live progress tracking, deck diff serialization, and v2 `.jsonl` replay timeline parser."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .evaluator import CapturedTrace, EvalResult, MatchupStats
    from .legality import CardCatalog, Deck

_SAFE_REPLAY_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,160}\.jsonl$")
_CARD_REF_RE = re.compile(r"^(p[12])-card-(\d+)$")
_REV_PREFIX_RE = re.compile(r"^r\d+:")


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    if not cleaned.endswith(".jsonl"):
        cleaned = f"{cleaned}.jsonl"
    cleaned = cleaned.replace("..", "_")
    if not _SAFE_REPLAY_FILENAME_RE.match(cleaned):
        cleaned = f"live_replay_{int(time.time() * 1000)}.jsonl"
    return cleaned


def compute_deck_diff(
    deck: Deck,
    baseline: Deck | None,
    catalog: CardCatalog | None = None,
) -> dict[str, Any]:
    """Compute added, removed, and copy-count-changed cards vs an optional baseline deck."""
    if baseline is None:
        return {"has_baseline": False, "added": [], "removed": [], "changed": []}

    def _name(cid: str) -> str:
        if catalog is None:
            return cid
        info = catalog.cards.get(cid)
        return info.name if info is not None else cid

    all_ids = sorted(set(deck.cards.keys()) | set(baseline.cards.keys()))
    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    changed: list[dict[str, Any]] = []
    for cid in all_ids:
        old_q = int(baseline.cards.get(cid, 0))
        new_q = int(deck.cards.get(cid, 0))
        if old_q == new_q:
            continue
        item = {
            "card_id": cid,
            "name": _name(cid),
            "from_qty": old_q,
            "to_qty": new_q,
            "delta": new_q - old_q,
        }
        if old_q == 0:
            added.append(item)
        elif new_q == 0:
            removed.append(item)
        else:
            changed.append(item)

    added.sort(key=lambda x: (-x["delta"], x["card_id"]))
    removed.sort(key=lambda x: (x["delta"], x["card_id"]))
    changed.sort(key=lambda x: (-abs(x["delta"]), x["card_id"]))
    return {
        "has_baseline": True,
        "added": added,
        "removed": removed,
        "changed": changed,
    }


def serialize_matchups(per_matchup: list[MatchupStats]) -> list[dict[str, Any]]:
    """Serialize `MatchupStats` entries sorted by descending Meta weight."""
    rows = [
        {
            "opponent_id": ms.opponent_id,
            "opponent_name": ms.opponent_name,
            "weight": float(ms.weight),
            "is_mirror": bool(ms.is_mirror),
            "games": int(ms.games),
            "wins": int(ms.wins),
            "win_rate": float(ms.win_rate),
            "p1_games": int(ms.p1_games),
            "p1_win_rate": float(ms.p1_win_rate),
            "p2_games": int(ms.p2_games),
            "p2_win_rate": float(ms.p2_win_rate),
        }
        for ms in per_matchup
    ]
    rows.sort(key=lambda r: (-r["weight"], r["opponent_name"]))
    return rows


class LiveProgressTracker:
    """Throttled atomic writer of `checkpoints/live_status.json` and mid-run replays."""

    def __init__(
        self,
        ckpt_dir: Path,
        leader_id: str,
        catalog: CardCatalog,
        *,
        human_deck: Deck | None = None,
        write_interval_s: float = 1.0,
        max_live_replays: int = 12,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.status_path = self.ckpt_dir / "live_status.json"
        self.replays_dir = self.ckpt_dir / "live_replays"
        self.leader_id = leader_id
        self.catalog = catalog
        self.human_deck = human_deck
        self.write_interval_s = max(0.05, float(write_interval_s))
        self.max_live_replays = max(1, int(max_live_replays))

        now = time.time()
        self._last_write_t = 0.0
        self._stage_unit_done: int | None = None
        self._stage_unit_total: int | None = None
        self._state: dict[str, Any] = {
            "leader": leader_id,
            "started_at": now,
            "updated_at": now,
            "total_games_done": 0,
            "finished": False,
            "stage_id": "init",
            "stage_label": "初始化引擎與模型",
            "stage_started_at": now,
            "stage_games_done": 0,
            "stage_games_total": None,
            "stage_pct": None,
            "games_per_sec": 0.0,
            "stage_eta_s": None,
            "detail": "",
            "leading_deck": None,
            "live_replays": [],
        }

    def _recompute_rates(self, now: float) -> None:
        done = int(self._state["stage_games_done"])
        total = self._state["stage_games_total"]
        stage_elapsed = max(0.001, now - float(self._state["stage_started_at"]))
        run_elapsed = max(0.001, now - float(self._state["started_at"]))
        if done > 0:
            rate = done / stage_elapsed
        elif self._state["total_games_done"] > 0:
            rate = int(self._state["total_games_done"]) / run_elapsed
        else:
            rate = 0.0
        self._state["games_per_sec"] = round(rate, 2)

        if self._stage_unit_total is not None and self._stage_unit_total > 0:
            u_done = max(0, int(self._stage_unit_done or 0))
            u_total = int(self._stage_unit_total)
            pct = min(100.0, max(0.0, (u_done / u_total) * 100.0))
            self._state["stage_pct"] = round(pct, 2)
            if u_done > 0:
                u_rate = u_done / stage_elapsed
                rem_u = max(0, u_total - u_done)
                self._state["stage_eta_s"] = round(rem_u / u_rate, 1) if u_rate > 0.0 else None
            else:
                self._state["stage_eta_s"] = None
        elif total is not None and int(total) > 0:
            total_i = int(total)
            pct = min(100.0, max(0.0, (done / total_i) * 100.0))
            self._state["stage_pct"] = round(pct, 2)
            rem = max(0, total_i - done)
            self._state["stage_eta_s"] = round(rem / rate, 1) if rate > 0.0 else None
        else:
            self._state["stage_pct"] = None
            self._state["stage_eta_s"] = None

    def flush(self, *, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_write_t) < self.write_interval_s:
            return
        self._state["updated_at"] = now
        self._recompute_rates(now)
        _atomic_write_json(self.status_path, self._state)
        self._last_write_t = now

    def start_stage(
        self,
        stage_id: str,
        stage_label: str,
        *,
        stage_games_total: int | None = None,
        detail: str = "",
    ) -> None:
        now = time.time()
        self._stage_unit_done = None
        self._stage_unit_total = None
        self._state["finished"] = False
        self._state["stage_id"] = stage_id
        self._state["stage_label"] = stage_label
        self._state["stage_started_at"] = now
        self._state["stage_games_done"] = 0
        self._state["stage_games_total"] = int(stage_games_total) if stage_games_total is not None else None
        self._state["detail"] = detail
        self.flush(force=True)

    def set_stage_progress(
        self,
        done_units: int,
        total_units: int,
        *,
        delta_games: int = 0,
        detail: str | None = None,
        force: bool = False,
    ) -> None:
        if delta_games > 0:
            dg = int(delta_games)
            self._state["total_games_done"] = int(self._state["total_games_done"]) + dg
            self._state["stage_games_done"] = int(self._state["stage_games_done"]) + dg
        self._stage_unit_done = max(0, int(done_units))
        self._stage_unit_total = max(1, int(total_units))
        if detail is not None:
            self._state["detail"] = detail
        self.flush(force=force)

    def set_stage_total(
        self,
        stage_games_total: int | None,
        *,
        detail: str | None = None,
        stage_label: str | None = None,
        force: bool = False,
    ) -> None:
        if stage_games_total is not None:
            self._state["stage_games_total"] = max(
                int(stage_games_total), int(self._state["stage_games_done"])
            )
        if detail is not None:
            self._state["detail"] = detail
        if stage_label is not None:
            self._state["stage_label"] = stage_label
        self.flush(force=force)

    def add_total_games(self, delta_games: int, *, detail: str | None = None, force: bool = False) -> None:
        if delta_games > 0:
            self._state["total_games_done"] = int(self._state["total_games_done"]) + int(delta_games)
        if detail is not None:
            self._state["detail"] = detail
        self.flush(force=force)

    def on_games_delta(self, delta_games: int, batch_done: int = 0, batch_total: int = 0) -> None:
        if delta_games <= 0:
            return
        self._state["total_games_done"] = int(self._state["total_games_done"]) + int(delta_games)
        self._state["stage_games_done"] = int(self._state["stage_games_done"]) + int(delta_games)
        total = self._state["stage_games_total"]
        if total is not None and int(self._state["stage_games_done"]) > int(total):
            self._state["stage_games_total"] = int(self._state["stage_games_done"])
        self.flush(force=False)

    def update_leading_deck(
        self,
        deck: Deck,
        eval_result: EvalResult,
        *,
        stage: str,
        gen: int | None = None,
        score: float | None = None,
    ) -> None:
        self._state["leading_deck"] = {
            "deck_id": deck.short_id(),
            "leader": deck.leader,
            "stage": stage,
            "gen": gen,
            "weighted_wr": float(eval_result.weighted_wr),
            "weighted_se": float(eval_result.weighted_se),
            "score": float(score) if score is not None else float(eval_result.weighted_wr),
            "total_games": int(eval_result.total_games),
            "cards": dict(sorted(deck.cards.items())),
            "sim_text": deck.to_sim_text(),
            "diff_vs_human": compute_deck_diff(deck, self.human_deck, self.catalog),
            "per_matchup": serialize_matchups(eval_result.per_matchup),
        }
        self.flush(force=True)

    def record_live_replay(
        self,
        trace: CapturedTrace,
        *,
        stage: str,
        label: str,
    ) -> dict[str, Any]:
        self.replays_dir.mkdir(parents=True, exist_ok=True)
        fname = _sanitize_filename(f"{stage}_{trace.filename}")
        dest = self.replays_dir / fname
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_text(trace.jsonl_text, encoding="utf-8")
        tmp.replace(dest)

        entry = {
            "filename": fname,
            "stage": stage,
            "label": label,
            "opponent_id": trace.opponent_id,
            "opponent_name": trace.opponent_name,
            "cand_seat": trace.cand_seat,
            "won": bool(trace.won),
            "turns": int(trace.turns),
            "created_at": time.time(),
        }
        existing = [r for r in self._state["live_replays"] if r.get("filename") != fname]
        existing.insert(0, entry)
        while len(existing) > self.max_live_replays:
            old = existing.pop()
            old_name = str(old.get("filename") or "")
            if _SAFE_REPLAY_FILENAME_RE.match(old_name) and ".." not in old_name:
                old_path = self.replays_dir / old_name
                if old_path.is_file():
                    try:
                        old_path.unlink()
                    except OSError:
                        pass
        self._state["live_replays"] = existing
        self.flush(force=True)
        return entry

    def finish(self, detail: str = "所有階段已完成") -> None:
        self._stage_unit_done = None
        self._stage_unit_total = None
        self._state["finished"] = True
        self._state["stage_id"] = "completed"
        self._state["stage_label"] = "已完成"
        self._state["stage_pct"] = 100.0
        self._state["stage_eta_s"] = 0.0
        self._state["detail"] = detail
        now = time.time()
        self._state["updated_at"] = now
        _atomic_write_json(self.status_path, self._state)
        self._last_write_t = now


def _expand_custom_deck(deck_dict: dict[str, Any] | None) -> list[str]:
    if not isinstance(deck_dict, dict):
        return []
    cards = deck_dict.get("cards")
    if isinstance(cards, list):
        return [str(x).upper() for x in cards]
    if isinstance(cards, dict):
        out: list[str] = []
        for cid, qty in sorted(cards.items()):
            q = int(qty)
            if q > 0:
                out.extend([str(cid).upper()] * q)
        return out
    return []


def _format_card_label(card_id: str, catalog: CardCatalog) -> str:
    info = catalog.cards.get(card_id)
    return f"{card_id} {info.name}" if info is not None else card_id


def parse_replay_timeline(
    jsonl_text: str,
    catalog: CardCatalog,
    assets_decks: dict[str, Any] | None = None,
    *,
    max_actions: int = 600,
) -> dict[str, Any]:
    """Parse an Open OPTCG v2 `.jsonl` replay into a Traditional Chinese turn-by-turn timeline."""
    header: dict[str, Any] | None = None
    decisions: list[dict[str, Any]] = []
    for raw_line in jsonl_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        kind = obj.get("kind")
        if kind == "header" and header is None:
            header = obj
        elif kind == "decision":
            decisions.append(obj)

    header = header or {}
    cfg = header.get("config") or {}
    scorer = header.get("scorer") or {}
    assets = assets_decks or {}

    def _deck_cards_and_leader(seat: str) -> tuple[list[str], str]:
        deck_id = str(cfg.get(f"{seat}Deck") or "")
        custom = cfg.get(f"{seat}CustomDeck")
        if isinstance(custom, dict):
            return _expand_custom_deck(custom), str(custom.get("leader") or "").upper()
        asset = assets.get(deck_id)
        if isinstance(asset, dict):
            return _expand_custom_deck(asset), str(asset.get("leader") or "").upper()
        # Fallback if deck_id looks like OP18-060#0
        guess = deck_id.split("#", 1)[0].split("-", 2)
        leader_guess = "-".join(guess[:2]).upper() if len(guess) >= 2 else deck_id.upper()
        return [], leader_guess

    p1_cards, p1_leader = _deck_cards_and_leader("p1")
    p2_cards, p2_leader = _deck_cards_and_leader("p2")
    seat_cards = {"p1": p1_cards, "p2": p2_cards}
    seat_leaders = {"p1": p1_leader, "p2": p2_leader}

    def _resolve_ref(ref: str) -> str:
        if ref in ("p1-leader", "p2-leader"):
            seat = ref[:2]
            lid = seat_leaders[seat]
            lbl = _format_card_label(lid, catalog) if lid else ref
            return f"{seat.upper()} 領航 ({lbl})"
        m = _CARD_REF_RE.match(ref)
        if m:
            seat = m.group(1)
            idx = int(m.group(2)) - 1
            cards = seat_cards.get(seat) or []
            if 0 <= idx < len(cards):
                return _format_card_label(cards[idx], catalog)
            return f"{seat.upper()} #{idx + 1}"
        if ref.startswith("mechanic-"):
            return ref.replace("mechanic-", "效果 ")
        return ref

    cand_seat = str(scorer.get("seat") or "p1")
    counts = {"play": 0, "attack": 0, "counter": 0, "activate": 0, "block": 0}
    turns_map: dict[int, list[dict[str, Any]]] = {}
    truncated = len(decisions) > max_actions
    all_turns: set[int] = set()

    for idx, dec in enumerate(decisions):
        turn = int(dec.get("turn") or 0)
        all_turns.add(turn)
        if idx >= max_actions:
            continue
        player = str(dec.get("player") or "")
        rev = int(dec.get("revision") if dec.get("revision") is not None else idx)
        raw_aid = str(dec.get("actionId") or "")
        body = _REV_PREFIX_RE.sub("", raw_aid)

        kind = "other"
        text = body
        if body == "mulligan:keep":
            kind, text = "mulligan", "保留起手手牌"
        elif body == "mulligan:mulligan":
            kind, text = "mulligan", "重抽起手手牌"
        elif body == "pass":
            kind, text = "pass", "結束回合"
        elif body == "pass-block":
            kind, text = "block", "不阻擋"
        elif body == "pass-counter":
            kind, text = "counter", "不反擊"
        elif body == "effect:done":
            kind, text = "effect", "完成效果選擇"
        elif body.startswith("play:"):
            parts = body.split(":", 2)
            kind = "play"
            counts["play"] += 1
            if len(parts) == 3:
                text = f"打出 {_resolve_ref(parts[2])}（花費 {parts[1]} DON!!）"
            else:
                text = f"打出 {_resolve_ref(parts[-1])}"
        elif body.startswith("activate:"):
            parts = body.split(":")
            kind = "activate"
            counts["activate"] += 1
            target = parts[-1]
            text = f"發動 {_resolve_ref(target)}"
        elif body.startswith("attach:"):
            target = body.split(":", 1)[1]
            kind = "attach"
            text = f"附加 DON!! → {_resolve_ref(target)}"
        elif body.startswith("attack:"):
            parts = body.split(":")
            kind = "attack"
            counts["attack"] += 1
            if len(parts) >= 3:
                text = f"攻擊：{_resolve_ref(parts[1])} → {_resolve_ref(parts[2])}"
            else:
                text = f"攻擊：{body}"
        elif body.startswith("block:"):
            target = body.split(":", 1)[1]
            kind = "block"
            counts["block"] += 1
            text = f"阻擋：{_resolve_ref(target)}"
        elif body.startswith("counter-event:"):
            target = body.split(":", 1)[1]
            kind = "counter"
            counts["counter"] += 1
            text = f"反擊事件：{_resolve_ref(target)}"
        elif body.startswith("counter:"):
            target = body.split(":", 1)[1]
            kind = "counter"
            counts["counter"] += 1
            text = f"反擊棄牌：{_resolve_ref(target)}"
        elif body.startswith("effect:"):
            rest = body.split(":", 1)[1]
            kind = "effect"
            if rest.startswith("order:"):
                text = f"效果順序：{rest.split(':', 1)[1]}"
            elif rest.startswith("reaction:"):
                text = f"觸發反制：{_resolve_ref(rest.split(':', 1)[1])}"
            else:
                text = f"選擇效果目標：{_resolve_ref(rest)}"
        else:
            text = re.sub(r"p[12]-card-\d+", lambda m: _resolve_ref(m.group(0)), body)

        turns_map.setdefault(turn, []).append(
            {
                "rev": rev,
                "player": player,
                "is_cand": player == cand_seat,
                "kind": kind,
                "text": text,
            }
        )

    turns_list = [{"turn": t, "actions": turns_map[t]} for t in sorted(turns_map.keys())]
    return {
        "meta": {
            "p1_deck": str(cfg.get("p1Deck") or ""),
            "p2_deck": str(cfg.get("p2Deck") or ""),
            "p1_leader": _format_card_label(p1_leader, catalog) if p1_leader else "",
            "p2_leader": _format_card_label(p2_leader, catalog) if p2_leader else "",
            "cand_seat": cand_seat,
            "won": scorer.get("won"),
            "opponent": str(scorer.get("opponent") or ""),
            "seed": str(cfg.get("seed") or ""),
            "total_turns": max(all_turns) if all_turns else 0,
            "total_decisions": len(decisions),
            "truncated": truncated,
        },
        "counts": counts,
        "turns": turns_list,
    }
