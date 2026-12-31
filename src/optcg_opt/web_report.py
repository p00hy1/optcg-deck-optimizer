"""Generate self-contained offline interactive HTML dashboards for single and multi-leader runs."""

from __future__ import annotations

import html
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

REPLAY_VIEWER_URL = "https://daavoo.github.io/open-optcg/#replay"

_CATEGORY_ORDER = {
    "leader": 0,
    "character": 1,
    "event": 2,
    "stage": 3,
}

_UNSAFE_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:")


def _esc(val: Any) -> str:
    """HTML-escape any value including quotes."""
    return html.escape("" if val is None else str(val), quote=True)


def _atomic_write_text(out_path: Path, content: str) -> Path:
    """Atomically write UTF-8 text via temp file in destination directory + os.replace."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target


def _sanitize_json_value(value: Any) -> Any:
    """Convert non-finite floats into JSON-safe values while preserving structure."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "∞" if value > 0 else "-∞"
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    # Handle numpy scalars or similar numeric wrappers if passed directly.
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            return _sanitize_json_value(item_fn())
        except (TypeError, ValueError):
            pass
    return str(value)


def _safe_json_for_script(data: Any) -> str:
    """Serialize JSON safely for embedding inside HTML <script type='application/json'>."""
    sanitized = _sanitize_json_value(data)
    raw = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f):
        return None
    return f


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_rel_href(raw_path: Any) -> str | None:
    """Permit only safe relative href paths (block javascript:/data:/http:// scheme injection)."""
    if not raw_path:
        return None
    s = str(raw_path).strip().replace("\\", "/")
    if not s or s.startswith("//") or _UNSAFE_SCHEME_RE.match(s):
        return None
    return s


def _fmt_pct_val(val: Any, decimals: int = 1, signed: bool = False) -> str:
    f = _safe_float(val)
    if f is None or math.isinf(f):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}%"
    return fmt.format(f * 100.0)


def _fmt_z_val(val: Any) -> str:
    if isinstance(val, str) and val in ("∞", "-∞"):
        return val
    f = _safe_float(val)
    if f is None:
        return "—"
    if math.isinf(f):
        return "∞" if f > 0 else "-∞"
    return f"{f:+.2f}" if f > 0 else f"{f:.2f}"


def _build_deck_rows(
    champion_cards: dict[str, Any],
    attribution_rows: list[dict[str, Any]],
    human_diff: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge deck card counts, attribution metadata, and human diff into sorted table rows."""
    attr_map = {str(r.get("card_id", "")): r for r in attribution_rows if isinstance(r, dict)}
    diff_rows = human_diff.get("diff_rows") or []
    diff_map = {str(r.get("card_id", "")): r for r in diff_rows if isinstance(r, dict)}
    has_human = bool(human_diff.get("has_human_baseline"))

    main_rows: list[dict[str, Any]] = []
    for raw_cid, raw_qty in champion_cards.items():
        cid = str(raw_cid)
        qty = _safe_int(raw_qty, 0)
        if qty <= 0:
            continue
        attr = attr_map.get(cid) or {}
        diff = diff_map.get(cid) or {}
        name = str(attr.get("name") or diff.get("name") or cid)
        category = str(attr.get("category") or "Other").strip() or "Other"
        cost = _safe_float(attr.get("cost"))
        counter = _safe_float(attr.get("counter"))
        delta: int | None
        human_copies: int | None
        if has_human:
            if diff:
                delta = _safe_int(diff.get("delta"), 0)
                human_copies = _safe_int(diff.get("human_copies"), qty - delta)
            else:
                delta = 0
                human_copies = qty
        else:
            delta = None
            human_copies = None
        main_rows.append(
            {
                "card_id": cid,
                "name": name,
                "category": category,
                "cost": int(cost) if cost is not None and cost.is_integer() else cost,
                "counter": int(counter) if counter is not None and counter.is_integer() else counter,
                "qty": qty,
                "human_copies": human_copies,
                "delta": delta,
            }
        )

    main_rows.sort(
        key=lambda r: (
            _CATEGORY_ORDER.get(r["category"].lower(), 9),
            r["category"].lower(),
            r["cost"] if isinstance(r["cost"], (int, float)) else 999,
            r["card_id"],
        )
    )

    cut_rows: list[dict[str, Any]] = []
    if has_human:
        for r in diff_rows:
            if not isinstance(r, dict):
                continue
            ch = _safe_int(r.get("champion_copies"), 0)
            hu = _safe_int(r.get("human_copies"), 0)
            if ch == 0 and hu > 0:
                cut_rows.append(
                    {
                        "card_id": str(r.get("card_id") or ""),
                        "name": str(r.get("name") or r.get("card_id") or ""),
                        "human_copies": hu,
                        "champion_copies": ch,
                        "delta": _safe_int(r.get("delta"), -hu),
                    }
                )
        cut_rows.sort(key=lambda r: (-r["human_copies"], r["card_id"]))

    return main_rows, cut_rows


def _normalize_h2h(
    raw_h2h: Any,
    leader_order: list[str],
) -> dict[str, Any]:
    """Normalize head-to-head list or nested dict into canonical row->col->{wr,games,wins}."""
    cells: dict[str, dict[str, dict[str, Any]]] = {}
    seen_ids: list[str] = []

    def _remember(lid: str) -> None:
        if lid and lid not in seen_ids:
            seen_ids.append(lid)

    for lid in leader_order:
        _remember(lid)

    def _store(row_l: str, col_l: str, payload: Any) -> None:
        if not row_l or not col_l:
            return
        _remember(row_l)
        _remember(col_l)
        if isinstance(payload, dict):
            wr = payload.get("wr")
            if wr is None:
                wr = payload.get("win_rate")
            games = payload.get("games")
            if games is None:
                games = payload.get("total_games")
            wins = payload.get("wins")
            entry = {
                "wr": _safe_float(wr),
                "games": _safe_int(games, 0) if games is not None else None,
                "wins": _safe_int(wins, 0) if wins is not None else None,
            }
        else:
            entry = {
                "wr": _safe_float(payload),
                "games": None,
                "wins": None,
            }
        cells.setdefault(row_l, {})[col_l] = entry

    if isinstance(raw_h2h, list):
        for item in raw_h2h:
            if not isinstance(item, dict):
                continue
            row_l = str(item.get("row_leader") or item.get("row") or "")
            col_l = str(item.get("col_leader") or item.get("col") or "")
            _store(row_l, col_l, item)
    elif isinstance(raw_h2h, dict):
        for row_l, row_map in raw_h2h.items():
            if not isinstance(row_map, dict):
                continue
            for col_l, payload in row_map.items():
                _store(str(row_l), str(col_l), payload)

    return {"leaders": seen_ids, "cells": cells}


_COMMON_CSS = """
:root {
  --bg: #0b0f17;
  --bg-accent: #101725;
  --surface: #121a2a;
  --surface-2: #182236;
  --surface-3: #1e2a42;
  --border: #26334d;
  --text: #eaf0f8;
  --muted: #92a3bd;
  --accent: #3b82f6;
  --accent-strong: #60a5fa;
  --accent-soft: rgba(59, 130, 246, 0.16);
  --pos: #10b981;
  --pos-soft: rgba(16, 185, 129, 0.16);
  --neg: #ef4444;
  --neg-soft: rgba(239, 68, 68, 0.16);
  --warn: #f59e0b;
  --warn-soft: rgba(245, 158, 11, 0.16);
  --purple: #a78bfa;
  --purple-soft: rgba(167, 139, 250, 0.16);
  --grid: rgba(146, 163, 189, 0.18);
  --shadow: 0 10px 28px rgba(0, 0, 0, 0.32);
  --font-sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}
:root[data-theme="light"] {
  --bg: #f3f6fb;
  --bg-accent: #eaf0f8;
  --surface: #ffffff;
  --surface-2: #f1f5fb;
  --surface-3: #e6ecf6;
  --border: #d4deec;
  --text: #0f172a;
  --muted: #52627b;
  --accent: #1d4ed8;
  --accent-strong: #1e40af;
  --accent-soft: rgba(29, 78, 216, 0.10);
  --pos: #059669;
  --pos-soft: rgba(5, 150, 105, 0.12);
  --neg: #dc2626;
  --neg-soft: rgba(220, 38, 38, 0.12);
  --warn: #d97706;
  --warn-soft: rgba(217, 119, 6, 0.12);
  --purple: #6d28d9;
  --purple-soft: rgba(109, 40, 217, 0.10);
  --grid: rgba(82, 98, 123, 0.20);
  --shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  font-family: var(--font-sans);
  background: var(--bg);
  color: var(--text);
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}
.mono { font-family: var(--font-mono); }
.num { font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; }
.topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  backdrop-filter: blur(10px);
  background: color-mix(in srgb, var(--surface) 88%, transparent);
  border-bottom: 1px solid var(--border);
}
.topbar-inner {
  max-width: 1320px;
  margin: 0 auto;
  padding: 12px 20px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
}
.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 700;
  font-size: 15px;
  letter-spacing: -0.01em;
}
.brand-mark {
  width: 28px;
  height: 28px;
  border-radius: 8px;
  background: linear-gradient(135deg, var(--accent), var(--purple));
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: #fff;
  font-size: 12px;
  font-weight: 800;
  flex-shrink: 0;
}
.nav-links {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.nav-links a {
  color: var(--muted);
  text-decoration: none;
  font-size: 13px;
  font-weight: 500;
  padding: 5px 10px;
  border-radius: 7px;
  transition: background 0.15s ease, color 0.15s ease;
}
.nav-links a:hover { background: var(--surface-2); color: var(--text); }
.btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text);
  font: inherit;
  font-size: 12.5px;
  font-weight: 600;
  padding: 6px 12px;
  border-radius: 8px;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease, transform 0.08s ease;
  text-decoration: none;
  white-space: nowrap;
}
.btn:hover { background: var(--surface-3); border-color: var(--accent); }
.btn:active { transform: translateY(1px); }
.btn-primary {
  background: var(--accent);
  border-color: var(--accent);
  color: #fff;
}
.btn-primary:hover { background: var(--accent-strong); border-color: var(--accent-strong); color: #fff; }
.btn-sm { padding: 4px 9px; font-size: 11.5px; border-radius: 6px; }
.btn-copied { background: var(--pos) !important; border-color: var(--pos) !important; color: #fff !important; }
.container {
  max-width: 1320px;
  margin: 0 auto;
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 20px;
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 18px 20px;
  box-shadow: var(--shadow);
}
.hero-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 14px;
  flex-wrap: wrap;
  margin-bottom: 16px;
}
.hero-title {
  margin: 0;
  font-size: 24px;
  font-weight: 800;
  letter-spacing: -0.02em;
  line-height: 1.2;
}
.hero-subtitle {
  margin-top: 6px;
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  color: var(--muted);
  font-size: 13px;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}
@media (max-width: 1024px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 600px) {
  .kpi-grid { grid-template-columns: 1fr; }
  .container { padding: 12px; }
  .card { padding: 14px; }
}
.kpi-box {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 14px 15px;
  display: flex;
  flex-direction: column;
  gap: 5px;
  min-width: 0;
}
.kpi-label {
  font-size: 11.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
}
.kpi-value {
  font-size: 25px;
  font-weight: 800;
  letter-spacing: -0.02em;
  font-variant-numeric: tabular-nums;
  line-height: 1.15;
}
.kpi-meta {
  font-size: 12px;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text);
  white-space: nowrap;
}
.pill-accent { background: var(--accent-soft); border-color: color-mix(in srgb, var(--accent) 40%, transparent); color: var(--accent-strong); }
.pill-pos { background: var(--pos-soft); border-color: color-mix(in srgb, var(--pos) 40%, transparent); color: var(--pos); }
.pill-neg { background: var(--neg-soft); border-color: color-mix(in srgb, var(--neg) 40%, transparent); color: var(--neg); }
.pill-warn { background: var(--warn-soft); border-color: color-mix(in srgb, var(--warn) 40%, transparent); color: var(--warn); }
.pill-purple { background: var(--purple-soft); border-color: color-mix(in srgb, var(--purple) 40%, transparent); color: var(--purple); }
.pill-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 2px; }
.section-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}
.section-title {
  margin: 0;
  font-size: 17px;
  font-weight: 700;
  letter-spacing: -0.01em;
}
.section-sub {
  font-size: 12.5px;
  color: var(--muted);
  margin-top: 2px;
}
.toolbar {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.search-input {
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--text);
  font: inherit;
  font-size: 13px;
  padding: 6px 12px;
  border-radius: 8px;
  min-width: 240px;
  outline: none;
}
.search-input:focus { border-color: var(--accent); box-shadow: 0 0 0 2px var(--accent-soft); }
.table-wrap {
  width: 100%;
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: 10px;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
thead th {
  background: var(--surface-2);
  color: var(--muted);
  font-weight: 700;
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  padding: 9px 11px;
  text-align: left;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
  user-select: none;
}
thead th.sortable { cursor: pointer; }
thead th.sortable:hover { color: var(--text); background: var(--surface-3); }
thead th.num { text-align: right; }
.sort-arrow { margin-left: 4px; font-size: 10px; opacity: 0.7; }
tbody td {
  padding: 8px 11px;
  border-bottom: 1px solid color-mix(in srgb, var(--border) 65%, transparent);
  vertical-align: middle;
}
tbody tr:last-child td { border-bottom: none; }
tbody tr:hover td { background: color-mix(in srgb, var(--surface-2) 65%, transparent); }
tr.group-row td {
  background: var(--surface-3) !important;
  color: var(--text);
  font-weight: 700;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  padding: 6px 11px;
}
.wr-bar-cell { min-width: 155px; }
.wr-bar-wrap { display: flex; align-items: center; gap: 8px; justify-content: flex-end; }
.wr-bar-track {
  position: relative;
  flex: 1;
  max-width: 96px;
  min-width: 52px;
  height: 8px;
  background: var(--surface-3);
  border-radius: 999px;
  overflow: hidden;
}
.wr-bar-fill { height: 100%; border-radius: 999px; }
.wr-bar-mid {
  position: absolute;
  left: 50%;
  top: 0;
  bottom: 0;
  width: 1px;
  background: var(--muted);
  opacity: 0.65;
}
.pos { color: var(--pos); font-weight: 600; }
.neg { color: var(--neg); font-weight: 600; }
.muted { color: var(--muted); }
.charts-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
}
@media (max-width: 960px) {
  .charts-grid { grid-template-columns: 1fr; }
}
.chart-full { grid-column: 1 / -1; }
.chart-panel {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px;
  position: relative;
  min-width: 0;
}
.chart-title {
  margin: 0 0 2px 0;
  font-size: 14px;
  font-weight: 700;
}
.chart-sub {
  font-size: 12px;
  color: var(--muted);
  margin-bottom: 10px;
}
.chart-svg-box { width: 100%; overflow-x: auto; }
.chart-svg-box svg { display: block; width: 100%; height: auto; }
.chart-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 8px;
  font-size: 11.5px;
  color: var(--muted);
}
.legend-item { display: inline-flex; align-items: center; gap: 5px; }
.legend-swatch { width: 12px; height: 3px; border-radius: 2px; display: inline-block; }
.legend-swatch.box { height: 10px; width: 10px; }
.svg-tooltip {
  position: fixed;
  z-index: 100;
  pointer-events: none;
  background: color-mix(in srgb, var(--surface) 96%, transparent);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 7px 10px;
  font-size: 12px;
  box-shadow: var(--shadow);
  max-width: 290px;
  white-space: pre-line;
  opacity: 0;
  transition: opacity 0.08s ease;
}
.svg-tooltip.visible { opacity: 1; }
.raw-deck-pre {
  margin: 12px 0 0 0;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 14px;
  font-family: var(--font-mono);
  font-size: 12px;
  line-height: 1.5;
  overflow-x: auto;
  white-space: pre;
}
.hidden { display: none !important; }
.cut-strip {
  margin-top: 12px;
  padding: 10px 12px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 10px;
}
.cut-strip-title {
  font-size: 11.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  margin-bottom: 7px;
}
.replay-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
  gap: 10px;
}
.replay-item {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 11px 13px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.replay-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.replay-file {
  font-family: var(--font-mono);
  font-size: 11.5px;
  color: var(--muted);
  word-break: break-all;
}
.empty-box {
  padding: 24px 16px;
  text-align: center;
  color: var(--muted);
  font-size: 13px;
  background: var(--surface-2);
  border: 1px dashed var(--border);
  border-radius: 10px;
}
.toast {
  position: fixed;
  right: 20px;
  bottom: 20px;
  z-index: 120;
  background: var(--surface);
  border: 1px solid var(--pos);
  color: var(--text);
  padding: 9px 14px;
  border-radius: 9px;
  font-size: 13px;
  font-weight: 600;
  box-shadow: var(--shadow);
  opacity: 0;
  transform: translateY(8px);
  pointer-events: none;
  transition: opacity 0.16s ease, transform 0.16s ease;
}
.toast.visible { opacity: 1; transform: translateY(0); }
.h2h-table th, .h2h-table td { text-align: center; padding: 7px 8px; border: 1px solid var(--border); }
.h2h-table th.row-hdr { text-align: left; background: var(--surface-2); white-space: nowrap; }
.h2h-cell {
  min-width: 76px;
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  font-weight: 700;
  cursor: default;
  transition: filter 0.1s ease;
}
.h2h-cell:hover { filter: brightness(1.16); outline: 2px solid var(--accent); outline-offset: -2px; }
.h2h-cell .h2h-games { display: block; font-size: 10px; font-weight: 500; opacity: 0.85; }
.h2h-diag { background: var(--surface-3); color: var(--muted); font-weight: 500; }
details.deck-acc {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  margin-bottom: 10px;
  overflow: hidden;
}
details.deck-acc:last-child { margin-bottom: 0; }
details.deck-acc > summary {
  list-style: none;
  cursor: pointer;
  padding: 12px 14px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  font-weight: 600;
}
details.deck-acc > summary::-webkit-details-marker { display: none; }
details.deck-acc > summary:hover { background: var(--surface-3); }
.deck-acc-body { padding: 0 14px 14px 14px; border-top: 1px solid var(--border); }
.footer-note {
  text-align: center;
  font-size: 12px;
  color: var(--muted);
  padding: 4px 0 16px 0;
}
"""

_COMMON_JS_HELPERS = r"""
const THEME_KEY = "optcg_dashboard_theme";
function applyTheme(theme) {
  const t = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", t);
  const btn = document.getElementById("theme-toggle");
  if (btn) btn.textContent = t === "light" ? "Dark Mode" : "Light Mode";
}
function initTheme() {
  let saved = "dark";
  try {
    const raw = window.localStorage.getItem(THEME_KEY);
    if (raw === "light" || raw === "dark") saved = raw;
  } catch (e) {}
  applyTheme(saved);
  const btn = document.getElementById("theme-toggle");
  if (btn) {
    btn.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
      applyTheme(next);
      try { window.localStorage.setItem(THEME_KEY, next); } catch (e) {}
    });
  }
}

let toastTimer = null;
function showToast(msg) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.add("visible");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("visible"), 2200);
}

function fallbackCopyText(text) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.top = "-9999px";
  ta.style.left = "-9999px";
  document.body.appendChild(ta);
  ta.focus();
  ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
  document.body.removeChild(ta);
  return ok;
}

function copyToClipboard(text, btn, successLabel) {
  const done = () => {
    showToast(successLabel || "Decklist copied to clipboard");
    if (btn) {
      const prev = btn.dataset.origLabel || btn.textContent;
      btn.dataset.origLabel = prev;
      btn.textContent = "Copied!";
      btn.classList.add("btn-copied");
      setTimeout(() => {
        btn.textContent = prev;
        btn.classList.remove("btn-copied");
      }, 1700);
    }
  };
  const fail = () => { showToast("Copy failed — use Raw Text to select manually"); };
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    navigator.clipboard.writeText(text).then(done, () => {
      if (fallbackCopyText(text)) done(); else fail();
    });
  } else {
    if (fallbackCopyText(text)) done(); else fail();
  }
}

function el(tag, props, children) {
  const node = document.createElement(tag);
  if (props) {
    for (const [k, v] of Object.entries(props)) {
      if (v === null || v === undefined) continue;
      if (k === "className") node.className = v;
      else if (k === "textContent") node.textContent = v;
      else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
      else node.setAttribute(k, String(v));
    }
  }
  if (children) {
    for (const c of children) {
      if (c === null || c === undefined || c === false) continue;
      node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    }
  }
  return node;
}

function svgEl(tag, attrs, children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) node.setAttribute(k, String(v));
    }
  }
  if (children) {
    for (const c of children) {
      if (c === null || c === undefined || c === false) continue;
      node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    }
  }
  return node;
}

const tooltipEl = () => document.getElementById("svg-tooltip");
function showTooltip(evt, text) {
  const tip = tooltipEl();
  if (!tip) return;
  tip.textContent = text;
  tip.classList.add("visible");
  moveTooltip(evt);
}
function moveTooltip(evt) {
  const tip = tooltipEl();
  if (!tip) return;
  const pad = 14;
  let x = evt.clientX + pad;
  let y = evt.clientY + pad;
  const rect = tip.getBoundingClientRect();
  if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
  if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
  tip.style.left = Math.max(8, x) + "px";
  tip.style.top = Math.max(8, y) + "px";
}
function hideTooltip() {
  const tip = tooltipEl();
  if (tip) tip.classList.remove("visible");
}

function fmtPct(v, dec, signed) {
  if (v === null || v === undefined || typeof v !== "number" || !Number.isFinite(v)) return "—";
  const pct = v * 100;
  const sign = signed && pct > 0 ? "+" : "";
  return sign + pct.toFixed(dec === undefined ? 1 : dec) + "%";
}
function fmtZ(v) {
  if (v === "∞" || v === "-∞") return v;
  if (v === null || v === undefined || typeof v !== "number") return "—";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "-∞";
  return (v > 0 ? "+" : "") + v.toFixed(2);
}
function parseSortNum(v) {
  if (v === "∞") return Infinity;
  if (v === "-∞") return -Infinity;
  if (typeof v === "number" && Number.isFinite(v)) return v;
  return null;
}
function compareVals(a, b, dir, isNumeric) {
  if (isNumeric) {
    const na = parseSortNum(a);
    const nb = parseSortNum(b);
    if (na === null && nb === null) return 0;
    if (na === null) return 1;
    if (nb === null) return -1;
    return dir === "asc" ? na - nb : nb - na;
  }
  const sa = String(a === null || a === undefined ? "" : a).toLowerCase();
  const sb = String(b === null || b === undefined ? "" : b).toLowerCase();
  if (sa < sb) return dir === "asc" ? -1 : 1;
  if (sa > sb) return dir === "asc" ? 1 : -1;
  return 0;
}
function isSafeRelHref(raw) {
  if (!raw) return false;
  const s = String(raw).trim().replace(/\\/g, "/");
  if (!s || s.startsWith("//") || /^[a-zA-Z][a-zA-Z0-9+.\-]*:/.test(s)) return false;
  return true;
}
"""

_SINGLE_DASHBOARD_JS = r"""
const DATA = JSON.parse(document.getElementById("dashboard-data").textContent);

function wrColor(wr) {
  if (wr === null || wr === undefined || !Number.isFinite(wr)) return "var(--muted)";
  if (wr >= 0.55) return "var(--pos)";
  if (wr < 0.45) return "var(--neg)";
  return "var(--accent)";
}

function renderDecklist() {
  const copyBtn = document.getElementById("copy-deck-btn");
  const toggleBtn = document.getElementById("toggle-raw-btn");
  const rawPre = document.getElementById("raw-deck-pre");
  if (rawPre) rawPre.textContent = DATA.deck_sim_text || "";
  if (copyBtn) {
    copyBtn.addEventListener("click", () => copyToClipboard(DATA.deck_sim_text || "", copyBtn, "50-card decklist copied!"));
  }
  if (toggleBtn && rawPre) {
    toggleBtn.addEventListener("click", () => {
      const hidden = rawPre.classList.toggle("hidden");
      toggleBtn.textContent = hidden ? "Show Import Text" : "Hide Import Text";
    });
  }

  const tbody = document.getElementById("deck-tbody");
  if (!tbody) return;
  tbody.textContent = "";
  const rows = DATA.deck_rows || [];
  if (!rows.length) {
    tbody.appendChild(el("tr", null, [el("td", { colSpan: "6", className: "muted", textContent: "No main-deck cards available." })]));
    return;
  }

  const groups = new Map();
  for (const r of rows) {
    const key = r.category || "Other";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  }
  for (const [cat, items] of groups.entries()) {
    const subtotal = items.reduce((acc, x) => acc + (x.qty || 0), 0);
    tbody.appendChild(
      el("tr", { className: "group-row" }, [
        el("td", { colSpan: "6", textContent: `${cat} (${subtotal} cards)` }),
      ])
    );
    for (const r of items) {
      let deltaNode;
      if (r.delta === null || r.delta === undefined) {
        deltaNode = el("span", { className: "muted", textContent: "—" });
      } else if (r.delta > 0) {
        deltaNode = el("span", { className: "pill pill-pos mono", textContent: `+${r.delta} (vs ${r.human_copies})` });
      } else if (r.delta < 0) {
        deltaNode = el("span", { className: "pill pill-neg mono", textContent: `${r.delta} (vs ${r.human_copies})` });
      } else {
        deltaNode = el("span", { className: "pill mono muted", textContent: "=" });
      }
      const ctrText = r.counter !== null && r.counter !== undefined && r.counter > 0 ? `+${r.counter}` : "—";
      tbody.appendChild(
        el("tr", null, [
          el("td", { className: "num mono", textContent: `${r.qty}×` }),
          el("td", { className: "mono", textContent: r.card_id }),
          el("td", { textContent: r.name }),
          el("td", { className: "num mono", textContent: r.cost !== null && r.cost !== undefined ? String(r.cost) : "—" }),
          el("td", { className: "num mono", textContent: ctrText }),
          el("td", { className: "num" }, [deltaNode]),
        ])
      );
    }
  }

  const cutBox = document.getElementById("cut-strip");
  const cutPills = document.getElementById("cut-pills");
  const cutRows = DATA.cut_rows || [];
  if (cutBox && cutPills && cutRows.length) {
    cutBox.classList.remove("hidden");
    cutPills.textContent = "";
    for (const c of cutRows) {
      cutPills.appendChild(
        el("span", {
          className: "pill pill-neg mono",
          title: c.name,
          textContent: `−${c.human_copies} ${c.card_id} ${c.name}`,
        })
      );
    }
  }
}

let matchupSort = { col: "weight", dir: "desc" };
function renderMatchups() {
  const tbody = document.getElementById("matchup-tbody");
  const hdrs = document.querySelectorAll("#matchup-table th.sortable");
  if (!tbody) return;
  const rows = [...(DATA.matchups || [])];
  if (!rows.length) {
    tbody.textContent = "";
    tbody.appendChild(el("tr", null, [el("td", { colSpan: "6", className: "muted", textContent: "No matchup evaluation data available." })]));
    return;
  }

  const numericCols = new Set(["weight", "games", "win_rate", "p1_win_rate", "p2_win_rate"]);
  rows.sort((a, b) => compareVals(a[matchupSort.col], b[matchupSort.col], matchupSort.dir, numericCols.has(matchupSort.col)));
  hdrs.forEach((th) => {
    const arrow = th.querySelector(".sort-arrow");
    if (!arrow) return;
    arrow.textContent = th.dataset.col === matchupSort.col ? (matchupSort.dir === "asc" ? "▲" : "▼") : "⇅";
  });

  tbody.textContent = "";
  for (const m of rows) {
    const oppCell = el("td", null, [
      el("span", { style: { fontWeight: "600" }, textContent: m.opponent_name || m.opponent_id }),
      " ",
      el("span", { className: "mono muted", style: { fontSize: "11.5px" }, textContent: m.opponent_id || "" }),
      m.is_mirror ? " " : null,
      m.is_mirror ? el("span", { className: "pill pill-purple", textContent: "Mirror" }) : null,
    ]);
    const wrPct = typeof m.win_rate === "number" && Number.isFinite(m.win_rate) ? Math.max(0, Math.min(100, m.win_rate * 100)) : 0;
    const barCell = el("td", { className: "num wr-bar-cell" }, [
      el("div", { className: "wr-bar-wrap" }, [
        el("div", { className: "wr-bar-track" }, [
          el("div", { className: "wr-bar-fill", style: { width: wrPct.toFixed(1) + "%", background: wrColor(m.win_rate) } }),
          el("div", { className: "wr-bar-mid" }),
        ]),
        el("span", { className: "mono", style: { fontWeight: "700", minWidth: "46px", color: wrColor(m.win_rate) }, textContent: fmtPct(m.win_rate, 1) }),
      ]),
    ]);
    const p1Text = `${fmtPct(m.p1_win_rate, 1)} (${m.p1_wins ?? 0}/${m.p1_games ?? 0})`;
    const p2Text = `${fmtPct(m.p2_win_rate, 1)} (${m.p2_wins ?? 0}/${m.p2_games ?? 0})`;
    const gamesNode = el("td", { className: "num mono" }, [
      document.createTextNode(String(m.games ?? 0)),
      m.truncated ? el("span", { className: "muted", style: { fontSize: "11px" }, textContent: ` (${m.truncated}t)` }) : null,
    ]);
    tbody.appendChild(
      el("tr", null, [
        oppCell,
        el("td", { className: "num mono", textContent: fmtPct(m.weight, 1) }),
        gamesNode,
        barCell,
        el("td", { className: "num mono", textContent: p1Text }),
        el("td", { className: "num mono", textContent: p2Text }),
      ])
    );
  }
}

function initMatchupSorting() {
  document.querySelectorAll("#matchup-table th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const col = th.dataset.col;
      if (matchupSort.col === col) matchupSort.dir = matchupSort.dir === "desc" ? "asc" : "desc";
      else matchupSort = { col, dir: col === "opponent_name" ? "asc" : "desc" };
      renderMatchups();
    });
  });
}

function roleBadgeClass(role) {
  const key = String(role || "").toLowerCase();
  if (key === "core") return "pill pill-pos";
  if (key === "tech") return "pill pill-purple";
  if (key === "weak") return "pill pill-neg";
  if (key === "flex") return "pill pill-accent";
  return "pill muted";
}

let attrSort = { col: "ablation_delta_wr", dir: "desc" };
let attrQuery = "";
let attrRoleFilter = "all";
function renderAttribution() {
  const tbody = document.getElementById("attr-tbody");
  const countEl = document.getElementById("attr-count");
  const hdrs = document.querySelectorAll("#attr-table th.sortable");
  if (!tbody) return;
  const allRows = DATA.attribution_rows || [];
  const q = attrQuery.trim().toLowerCase();
  const rows = allRows.filter((r) => {
    if (attrRoleFilter !== "all") {
      if (String(r.role || "").toLowerCase() !== attrRoleFilter) return false;
    }
    if (!q) return true;
    return (
      String(r.card_id || "").toLowerCase().includes(q) ||
      String(r.name || "").toLowerCase().includes(q) ||
      String(r.category || "").toLowerCase().includes(q) ||
      String(r.role || "").toLowerCase().includes(q) ||
      String(r.role_label_zh || "").toLowerCase().includes(q) ||
      String(r.top_matchup || "").toLowerCase().includes(q)
    );
  });

  if (countEl) countEl.textContent = `Showing ${rows.length} / ${allRows.length} cards`;
  const numericCols = new Set(["copies", "ablation_delta_wr", "ablation_z", "top_matchup_delta", "opening_wr", "drawn_wr", "played_wr", "play_rate"]);
  rows.sort((a, b) => compareVals(a[attrSort.col], b[attrSort.col], attrSort.dir, numericCols.has(attrSort.col)));
  hdrs.forEach((th) => {
    const arrow = th.querySelector(".sort-arrow");
    if (!arrow) return;
    arrow.textContent = th.dataset.col === attrSort.col ? (attrSort.dir === "asc" ? "▲" : "▼") : "⇅";
  });

  tbody.textContent = "";
  if (!rows.length) {
    const filtered = Boolean(q) || attrRoleFilter !== "all";
    tbody.appendChild(el("tr", null, [el("td", { colSpan: "12", className: "muted", textContent: filtered ? "No cards match your filter." : "No card attribution rows available." })]));
    return;
  }

  for (const r of rows) {
    const abVal = r.ablation_delta_wr;
    const abCls = typeof abVal === "number" ? (abVal > 0 ? "pos" : abVal < 0 ? "neg" : "muted") : "muted";
    const abTitle = r.ablation_replacement ? `Replaced 1× with ${r.ablation_replacement}` : "";
    const playPct = typeof r.play_rate === "number" && Number.isFinite(r.play_rate) ? Math.max(0, Math.min(100, r.play_rate * 100)) : 0;

    const roleText = r.role_label_zh || r.role || "";
    const roleCell = el("td", null, [
      roleText ? el("span", { className: roleBadgeClass(r.role), textContent: String(roleText) }) : el("span", { className: "muted", textContent: "—" }),
    ]);

    const topName = r.top_matchup ? String(r.top_matchup) : "";
    const topD = r.top_matchup_delta;
    let topCell;
    if (topName) {
      const topChildren = [document.createTextNode(topName)];
      if (typeof topD === "number" && Number.isFinite(topD)) {
        topChildren.push(" ");
        topChildren.push(el("span", { className: topD > 0 ? "pos mono" : topD < 0 ? "neg mono" : "muted mono", textContent: `(${fmtPct(topD, 1, true)})` }));
      }
      topCell = el("td", null, topChildren);
    } else {
      topCell = el("td", { className: "muted", textContent: "—" });
    }

    tbody.appendChild(
      el("tr", null, [
        el("td", { className: "mono", textContent: r.card_id || "" }),
        el("td", { textContent: r.name || "" }),
        el("td", { className: "muted", textContent: r.category || "—" }),
        roleCell,
        el("td", { className: "num mono", textContent: String(r.copies ?? 0) }),
        el("td", { className: `num mono ${abCls}`, title: abTitle, textContent: fmtPct(abVal, 2, true) }),
        el("td", { className: "num mono", textContent: fmtZ(r.ablation_z) }),
        topCell,
        el("td", { className: "num mono", textContent: fmtPct(r.opening_wr, 1) }),
        el("td", { className: "num mono", textContent: fmtPct(r.drawn_wr, 1) }),
        el("td", { className: "num mono", textContent: fmtPct(r.played_wr, 1) }),
        el("td", { className: "num" }, [
          el("div", { className: "wr-bar-wrap" }, [
            el("div", { className: "wr-bar-track", style: { maxWidth: "56px", minWidth: "36px" } }, [
              el("div", { className: "wr-bar-fill", style: { width: playPct.toFixed(1) + "%", background: "var(--accent)" } }),
            ]),
            el("span", { className: "mono", style: { minWidth: "42px" }, textContent: fmtPct(r.play_rate, 1) }),
          ]),
        ]),
      ])
    );
  }
}

function initAttributionControls() {
  const input = document.getElementById("attr-search");
  if (input) {
    input.addEventListener("input", () => {
      attrQuery = input.value;
      renderAttribution();
    });
  }
  const filterBtns = document.querySelectorAll("#attr-role-filters button[data-role]");
  filterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      attrRoleFilter = String(btn.dataset.role || "all").toLowerCase();
      filterBtns.forEach((b) => {
        b.classList.toggle("btn-primary", b === btn);
      });
      renderAttribution();
    });
  });
  document.querySelectorAll("#attr-table th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const col = th.dataset.col;
      if (attrSort.col === col) attrSort.dir = attrSort.dir === "desc" ? "asc" : "desc";
      else attrSort = { col, dir: col === "card_id" || col === "name" || col === "category" || col === "role_label_zh" ? "asc" : "desc" };
      renderAttribution();
    });
  });
}

function renderEvolutionChart() {
  const box = document.getElementById("chart-evo");
  if (!box) return;
  box.textContent = "";
  const history = DATA.history || [];
  const humanWr = DATA.human_wr;

  if (!history.length) {
    box.appendChild(el("div", { className: "empty-box", textContent: "No evolution history recorded for this run." }));
    return;
  }

  const W = 920, H = 310;
  const padL = 56, padR = 24, padT = 26, padB = 54;
  const pw = W - padL - padR, ph = H - padT - padB;

  const ys = [];
  for (const h of history) {
    const b = (h.best_wr || 0) * 100;
    const s = (h.best_se || 0) * 100;
    const m = (h.mean_wr || 0) * 100;
    ys.push(b - 1.96 * s, b + 1.96 * s, m);
  }
  if (typeof humanWr === "number" && Number.isFinite(humanWr)) ys.push(humanWr * 100);
  let yMin = Math.floor((Math.min(...ys) - 3) / 5) * 5;
  let yMax = Math.ceil((Math.max(...ys) + 3) / 5) * 5;
  yMin = Math.max(0, Math.min(90, yMin));
  yMax = Math.min(100, Math.max(yMin + 10, yMax));

  const xOf = (i) => history.length === 1 ? padL + pw / 2 : padL + (i / (history.length - 1)) * pw;
  const yOf = (pct) => padT + ((yMax - pct) / (yMax - yMin)) * ph;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Evolution Win Rate Curve" });

  // Horizontal grid lines
  const ticks = 5;
  for (let t = 0; t <= ticks; t++) {
    const val = yMin + (t / ticks) * (yMax - yMin);
    const y = yOf(val);
    svg.appendChild(svgEl("line", { x1: padL, x2: W - padR, y1: y, y2: y, stroke: "var(--grid)", "stroke-dasharray": "3 3" }));
    svg.appendChild(svgEl("text", { x: padL - 8, y: y + 4, fill: "var(--muted)", "font-size": "11", "text-anchor": "end" }, [val.toFixed(0) + "%"]));
  }

  // Stage transition markers
  let prevStage = history[0].stage || "";
  for (let i = 1; i < history.length; i++) {
    const st = history[i].stage || "";
    if (st !== prevStage) {
      const mx = (xOf(i - 1) + xOf(i)) / 2;
      svg.appendChild(svgEl("line", { x1: mx, x2: mx, y1: padT, y2: H - padB, stroke: "var(--neg)", "stroke-dasharray": "4 4", opacity: "0.75" }));
      svg.appendChild(svgEl("text", { x: mx + 4, y: padT + 12, fill: "var(--neg)", "font-size": "10.5", "font-weight": "700" }, [st]));
      prevStage = st;
    }
  }

  // Human baseline dashed line
  if (typeof humanWr === "number" && Number.isFinite(humanWr)) {
    const hy = yOf(humanWr * 100);
    svg.appendChild(svgEl("line", { x1: padL, x2: W - padR, y1: hy, y2: hy, stroke: "var(--warn)", "stroke-width": "2", "stroke-dasharray": "7 4" }));
    svg.appendChild(svgEl("text", { x: W - padR - 4, y: hy - 5, fill: "var(--warn)", "font-size": "10.5", "font-weight": "700", "text-anchor": "end" }, [`Human ${(humanWr * 100).toFixed(1)}%`]));
  }

  // 95% CI band
  if (history.length >= 2) {
    const upper = history.map((h, i) => `${xOf(i).toFixed(1)},${yOf(Math.min(100, ((h.best_wr || 0) + 1.96 * (h.best_se || 0)) * 100)).toFixed(1)}`);
    const lower = [...history].reverse().map((h, ri) => {
      const i = history.length - 1 - ri;
      return `${xOf(i).toFixed(1)},${yOf(Math.max(0, ((h.best_wr || 0) - 1.96 * (h.best_se || 0)) * 100)).toFixed(1)}`;
    });
    svg.appendChild(svgEl("polygon", { points: upper.concat(lower).join(" "), fill: "var(--accent)", opacity: "0.17" }));
  }

  // Mean WR line
  const meanPts = history.map((h, i) => `${xOf(i).toFixed(1)},${yOf((h.mean_wr || 0) * 100).toFixed(1)}`).join(" ");
  if (history.length >= 2) {
    svg.appendChild(svgEl("polyline", { points: meanPts, fill: "none", stroke: "var(--pos)", "stroke-width": "2", "stroke-dasharray": "5 3" }));
  }

  // Best WR line
  const bestPts = history.map((h, i) => `${xOf(i).toFixed(1)},${yOf((h.best_wr || 0) * 100).toFixed(1)}`).join(" ");
  if (history.length >= 2) {
    svg.appendChild(svgEl("polyline", { points: bestPts, fill: "none", stroke: "var(--accent)", "stroke-width": "2.6" }));
  }

  // X-axis labels
  const step = Math.max(1, Math.ceil(history.length / 10));
  history.forEach((h, i) => {
    const x = xOf(i);
    if (i % step === 0 || i === history.length - 1) {
      const shortStage = String(h.stage || "S").replace("_ga", "").replace("stage", "S");
      const lbl = `${shortStage}-G${h.gen ?? i}`;
      svg.appendChild(svgEl("text", { x, y: H - padB + 18, fill: "var(--muted)", "font-size": "10.5", "text-anchor": "middle" }, [lbl]));
    }
    const tipText = [
      `${h.stage || "stage"} • Gen ${h.gen ?? i}`,
      `Best WR: ${fmtPct(h.best_wr, 2)} ± ${fmtPct(h.best_se, 2)}`,
      `Pop Mean: ${fmtPct(h.mean_wr, 2)}`,
      h.best_deck_id ? `Deck ID: ${h.best_deck_id}` : null,
      h.unique_cards_in_pop ? `Unique Cards in Pop: ${h.unique_cards_in_pop}` : null,
    ].filter(Boolean).join("\n");

    const dotMean = svgEl("circle", { cx: x, cy: yOf((h.mean_wr || 0) * 100), r: "3.5", fill: "var(--pos)" });
    const dotBest = svgEl("circle", { cx: x, cy: yOf((h.best_wr || 0) * 100), r: "5", fill: "var(--accent)", stroke: "var(--surface)", "stroke-width": "1.6", style: "cursor:pointer" });
    const hit = svgEl("rect", { x: x - Math.max(10, pw / Math.max(history.length * 2, 1)), y: padT, width: Math.max(20, pw / Math.max(history.length, 1)), height: ph, fill: "transparent", style: "cursor:crosshair" });
    hit.addEventListener("mouseenter", (e) => showTooltip(e, tipText));
    hit.addEventListener("mousemove", moveTooltip);
    hit.addEventListener("mouseleave", hideTooltip);
    svg.appendChild(dotMean);
    svg.appendChild(dotBest);
    svg.appendChild(hit);
  });

  // Axes baseline
  svg.appendChild(svgEl("line", { x1: padL, x2: padL, y1: padT, y2: H - padB, stroke: "var(--border)" }));
  svg.appendChild(svgEl("line", { x1: padL, x2: W - padR, y1: H - padB, y2: H - padB, stroke: "var(--border)" }));
  box.appendChild(svg);
}

function renderGroupedBarChart(containerId, categories, aiVals, humanVals, hasHuman, unitLabel) {
  const box = document.getElementById(containerId);
  if (!box) return;
  box.textContent = "";
  if (!categories.length) {
    box.appendChild(el("div", { className: "empty-box", textContent: "No profile data available." }));
    return;
  }

  const W = 460, H = 250;
  const padL = 40, padR = 16, padT = 18, padB = 42;
  const pw = W - padL - padR, ph = H - padT - padB;
  const maxVal = Math.max(4, ...aiVals, ...(hasHuman ? humanVals : [0]));
  const yMax = Math.ceil(maxVal / 2) * 2;
  const yOf = (v) => padT + ((yMax - v) / yMax) * ph;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  const ticks = 4;
  for (let t = 0; t <= ticks; t++) {
    const val = (t / ticks) * yMax;
    const y = yOf(val);
    svg.appendChild(svgEl("line", { x1: padL, x2: W - padR, y1: y, y2: y, stroke: "var(--grid)", "stroke-dasharray": "3 3" }));
    svg.appendChild(svgEl("text", { x: padL - 6, y: y + 4, fill: "var(--muted)", "font-size": "10.5", "text-anchor": "end" }, [String(Math.round(val))]));
  }

  const slotW = pw / categories.length;
  const barW = hasHuman ? Math.min(20, slotW * 0.34) : Math.min(28, slotW * 0.54);
  const gap = 3;

  categories.forEach((cat, i) => {
    const cx = padL + i * slotW + slotW / 2;
    const a = aiVals[i] || 0;
    const h = humanVals[i] || 0;
    const tip = hasHuman
      ? `${cat}\nAI Champion: ${a} ${unitLabel}\nHuman Baseline: ${h} ${unitLabel}\nΔ: ${a - h >= 0 ? "+" : ""}${a - h}`
      : `${cat}\nAI Champion: ${a} ${unitLabel}`;

    if (hasHuman) {
      const ha = svgEl("rect", { x: cx - barW - gap / 2, y: yOf(h), width: barW, height: Math.max(0, yOf(0) - yOf(h)), rx: "3", fill: "var(--muted)", opacity: "0.65" });
      const aa = svgEl("rect", { x: cx + gap / 2, y: yOf(a), width: barW, height: Math.max(0, yOf(0) - yOf(a)), rx: "3", fill: "var(--accent)" });
      svg.appendChild(ha);
      svg.appendChild(aa);
    } else {
      svg.appendChild(svgEl("rect", { x: cx - barW / 2, y: yOf(a), width: barW, height: Math.max(0, yOf(0) - yOf(a)), rx: "3", fill: "var(--accent)" }));
    }

    svg.appendChild(svgEl("text", { x: cx, y: H - padB + 16, fill: "var(--muted)", "font-size": "10.5", "text-anchor": "middle" }, [cat]));
    const hit = svgEl("rect", { x: padL + i * slotW, y: padT, width: slotW, height: ph, fill: "transparent", style: "cursor:pointer" });
    hit.addEventListener("mouseenter", (e) => showTooltip(e, tip));
    hit.addEventListener("mousemove", moveTooltip);
    hit.addEventListener("mouseleave", hideTooltip);
    svg.appendChild(hit);
  });

  svg.appendChild(svgEl("line", { x1: padL, x2: W - padR, y1: yOf(0), y2: yOf(0), stroke: "var(--border)" }));
  box.appendChild(svg);
}

function renderProfileCharts() {
  const aiProf = DATA.champion_profile || {};
  const huProf = DATA.human_profile || null;
  const hasHuman = Boolean(huProf);

  const curveKeysSet = new Set(Object.keys(aiProf.curve || {}));
  if (huProf) Object.keys(huProf.curve || {}).forEach((k) => curveKeysSet.add(k));
  const curveKeys = [...curveKeysSet].sort((a, b) => {
    const na = /^\d+$/.test(a) ? parseInt(a, 10) : 99;
    const nb = /^\d+$/.test(b) ? parseInt(b, 10) : 99;
    return na - nb || a.localeCompare(b);
  });
  renderGroupedBarChart(
    "chart-cost",
    curveKeys.map((k) => (k === "none" ? "N/A" : `C${k}`)),
    curveKeys.map((k) => (aiProf.curve || {})[k] || 0),
    curveKeys.map((k) => ((huProf && huProf.curve) || {})[k] || 0),
    hasHuman,
    "cards"
  );

  const ctrLabels = ["2k Ctr", "1k Ctr", "Non-Ctr", "Triggers"];
  const ctrKeys = ["counter_2k", "counter_1k", "non_counter", "triggers"];
  renderGroupedBarChart(
    "chart-counter",
    ctrLabels,
    ctrKeys.map((k) => aiProf[k] || 0),
    ctrKeys.map((k) => (huProf ? huProf[k] || 0 : 0)),
    hasHuman,
    "cards"
  );
}

function renderDiffChart() {
  const box = document.getElementById("chart-diff");
  if (!box) return;
  box.textContent = "";
  const hd = DATA.human_diff || {};
  const rows = (hd.diff_rows || []).slice(0, 22);
  if (!rows.length) {
    const msg = hd.has_human_baseline
      ? "Champion matches Human Baseline identically (100.0% overlap)."
      : "No Human Baseline list available for this Leader.";
    box.appendChild(el("div", { className: "empty-box", textContent: msg }));
    return;
  }

  const rowH = 26;
  const W = 920;
  const padL = 215, padR = 44, padT = 18, padB = 30;
  const H = padT + padB + rows.length * rowH;
  const pw = W - padL - padR;
  const maxAbs = Math.max(1, ...rows.map((r) => Math.abs(r.delta || 0)));
  const zeroX = padL + pw / 2;
  const halfW = pw / 2;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Human vs AI Deck Diff" });

  // Vertical integer ticks
  for (let d = -maxAbs; d <= maxAbs; d++) {
    const x = zeroX + (d / maxAbs) * halfW;
    svg.appendChild(svgEl("line", { x1: x, x2: x, y1: padT, y2: H - padB, stroke: d === 0 ? "var(--text)" : "var(--grid)", "stroke-width": d === 0 ? "1.3" : "1", opacity: d === 0 ? "0.7" : "1" }));
    svg.appendChild(svgEl("text", { x, y: H - padB + 16, fill: "var(--muted)", "font-size": "10.5", "text-anchor": "middle" }, [d > 0 ? `+${d}` : String(d)]));
  }

  rows.forEach((r, i) => {
    const y = padT + i * rowH;
    const d = r.delta || 0;
    const bw = (Math.abs(d) / maxAbs) * halfW;
    const bx = d >= 0 ? zeroX : zeroX - bw;
    const color = d >= 0 ? "var(--pos)" : "var(--neg)";
    const rawName = String(r.name || r.card_id || "");
    const shortName = rawName.length > 18 ? rawName.slice(0, 17) + "…" : rawName;
    const lbl = `${r.card_id} ${shortName} (${r.human_copies}→${r.champion_copies})`;

    svg.appendChild(svgEl("text", { x: padL - 10, y: y + rowH / 2 + 4, fill: "var(--text)", "font-size": "11", "text-anchor": "end" }, [lbl]));
    svg.appendChild(svgEl("rect", { x: bx, y: y + 5, width: Math.max(2, bw), height: rowH - 10, rx: "3", fill: color }));
    svg.appendChild(svgEl("text", {
      x: d >= 0 ? bx + bw + 5 : bx - 5,
      y: y + rowH / 2 + 4,
      fill: color,
      "font-size": "10.5",
      "font-weight": "700",
      "text-anchor": d >= 0 ? "start" : "end",
    }, [d > 0 ? `+${d}` : String(d)]));

    const tip = `${r.card_id} — ${rawName}\nHuman: ${r.human_copies}× → AI Champion: ${r.champion_copies}× (Δ ${d > 0 ? "+" : ""}${d})`;
    const hit = svgEl("rect", { x: 0, y, width: W, height: rowH, fill: "transparent", style: "cursor:pointer" });
    hit.addEventListener("mouseenter", (e) => showTooltip(e, tip));
    hit.addEventListener("mousemove", moveTooltip);
    hit.addEventListener("mouseleave", hideTooltip);
    svg.appendChild(hit);
  });

  box.appendChild(svg);
}

function renderReplays() {
  const container = document.getElementById("replays-container");
  if (!container) return;
  container.textContent = "";
  const replays = DATA.replays || [];
  if (!replays.length) {
    container.appendChild(el("div", { className: "empty-box", textContent: "No replay traces captured for this run." }));
    return;
  }
  const grid = el("div", { className: "replay-grid" });
  for (const rep of replays) {
    const won = Boolean(rep.won);
    const fname = String(rep.filename || "");
    const relPath = `replays/${fname}`;
    const copyFnBtn = el("button", {
      className: "btn btn-sm",
      type: "button",
      textContent: "Copy path",
      onClick: () => copyToClipboard(relPath, copyFnBtn, "Replay path copied!"),
    });
    grid.appendChild(
      el("div", { className: "replay-item" }, [
        el("div", { className: "replay-top" }, [
          el("span", { className: won ? "pill pill-pos" : "pill pill-neg", textContent: won ? "WIN" : "LOSS" }),
          el("span", { className: "pill mono", textContent: `${String(rep.cand_seat || "?").toUpperCase()} • ${rep.turns ?? "?"} turns` }),
        ]),
        el("div", { style: { fontWeight: "600", fontSize: "13px" }, textContent: `vs ${rep.opponent_name || rep.opponent_id || "Opponent"}` }),
        el("div", { className: "replay-file", textContent: relPath }),
        el("div", { className: "toolbar" }, [copyFnBtn]),
      ])
    );
  }
  container.appendChild(grid);
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  renderDecklist();
  initMatchupSorting();
  renderMatchups();
  initAttributionControls();
  renderAttribution();
  renderEvolutionChart();
  renderProfileCharts();
  renderDiffChart();
  renderReplays();
});
"""

_MULTI_DASHBOARD_JS = r"""
const DATA = JSON.parse(document.getElementById("multi-data").textContent);

function wrColor(wr) {
  if (wr === null || wr === undefined || !Number.isFinite(wr)) return "var(--muted)";
  if (wr >= 0.55) return "var(--pos)";
  if (wr < 0.45) return "var(--neg)";
  return "var(--accent)";
}

function heatBg(wr) {
  if (wr === null || wr === undefined || !Number.isFinite(wr)) return "var(--surface-2)";
  const clamped = Math.max(0.25, Math.min(0.75, wr));
  const t = (clamped - 0.5) / 0.25; // -1 .. +1
  if (t >= 0) {
    const alpha = (0.12 + 0.42 * t).toFixed(3);
    return `rgba(16, 185, 129, ${alpha})`;
  }
  const alpha = (0.12 + 0.42 * Math.abs(t)).toFixed(3);
  return `rgba(239, 68, 68, ${alpha})`;
}

let lbSort = { col: "heldout_wr", dir: "desc" };
function renderLeaderboard() {
  const tbody = document.getElementById("lb-tbody");
  const hdrs = document.querySelectorAll("#lb-table th.sortable");
  if (!tbody) return;
  const rows = [...(DATA.leaders || [])];
  if (!rows.length) {
    tbody.textContent = "";
    tbody.appendChild(el("tr", null, [el("td", { colSpan: "7", className: "muted", textContent: "No leader entries found in multi_summary." })]));
    return;
  }

  const numericCols = new Set(["heldout_wr", "vs_human_delta"]);
  rows.sort((a, b) => compareVals(a[lbSort.col], b[lbSort.col], lbSort.dir, numericCols.has(lbSort.col)));
  hdrs.forEach((th) => {
    const arrow = th.querySelector(".sort-arrow");
    if (!arrow) return;
    arrow.textContent = th.dataset.col === lbSort.col ? (lbSort.dir === "asc" ? "▲" : "▼") : "⇅";
  });

  tbody.textContent = "";
  rows.forEach((row, idx) => {
    const wrPct = typeof row.heldout_wr === "number" && Number.isFinite(row.heldout_wr)
      ? Math.max(0, Math.min(100, row.heldout_wr * 100))
      : 0;
    const sePart = typeof row.heldout_se === "number" && Number.isFinite(row.heldout_se)
      ? `±${(row.heldout_se * 100).toFixed(1)}%`
      : "";
    const ciPart = (typeof row.ci95_low === "number" && typeof row.ci95_high === "number")
      ? `[${(row.ci95_low * 100).toFixed(1)}%, ${(row.ci95_high * 100).toFixed(1)}%]`
      : "";
    const subParts = [sePart, ciPart].filter(Boolean).join(" • ");

    const deltaVal = row.vs_human_delta;
    const deltaNode = typeof deltaVal === "number" && Number.isFinite(deltaVal)
      ? el("span", { className: deltaVal > 0 ? "pos mono" : deltaVal < 0 ? "neg mono" : "mono muted", textContent: fmtPct(deltaVal, 2, true) })
      : el("span", { className: "muted", textContent: "—" });

    const leaderCell = el("td", null, [
      el("span", { className: "pill mono", style: { marginRight: "7px" }, textContent: `#${idx + 1}` }),
      el("span", { style: { fontWeight: "700" }, textContent: row.leader_name || row.leader || "—" }),
      " ",
      row.leader && row.leader_name !== row.leader
        ? el("span", { className: "mono muted", style: { fontSize: "11.5px" }, textContent: row.leader })
        : null,
    ]);

    let linkCell;
    if (isSafeRelHref(row.dashboard_rel_path)) {
      linkCell = el("td", { className: "num" }, [
        el("a", { className: "btn btn-sm", href: String(row.dashboard_rel_path).trim(), textContent: "Open Report →" }),
      ]);
    } else {
      linkCell = el("td", { className: "num muted", textContent: "—" });
    }

    tbody.appendChild(
      el("tr", null, [
        leaderCell,
        el("td", { className: "mono", textContent: row.champion_id || "—" }),
        el("td", null, [el("span", { className: "pill", textContent: row.format_name || DATA.format_name || "—" })]),
        el("td", { className: "num wr-bar-cell" }, [
          el("div", { className: "wr-bar-wrap" }, [
            el("div", { className: "wr-bar-track" }, [
              el("div", { className: "wr-bar-fill", style: { width: wrPct.toFixed(1) + "%", background: wrColor(row.heldout_wr) } }),
              el("div", { className: "wr-bar-mid" }),
            ]),
            el("span", { className: "mono", style: { fontWeight: "700", minWidth: "50px", color: wrColor(row.heldout_wr) }, textContent: fmtPct(row.heldout_wr, 1) }),
          ]),
          subParts ? el("div", { className: "muted mono", style: { fontSize: "10.5px", marginTop: "2px" }, textContent: subParts }) : null,
        ]),
        el("td", { className: "num" }, [deltaNode]),
        el("td", { className: "muted", textContent: row.objective || DATA.objective || "—" }),
        linkCell,
      ])
    );
  });
}

function initLeaderboardSorting() {
  document.querySelectorAll("#lb-table th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const col = th.dataset.col;
      if (lbSort.col === col) lbSort.dir = lbSort.dir === "desc" ? "asc" : "desc";
      else lbSort = { col, dir: col === "leader_name" || col === "champion_id" ? "asc" : "desc" };
      renderLeaderboard();
    });
  });
}

function renderHeatmap() {
  const box = document.getElementById("h2h-container");
  if (!box) return;
  box.textContent = "";
  const h2h = DATA.head_to_head || { leaders: [], cells: {} };
  const ids = h2h.leaders || [];
  const cells = h2h.cells || {};
  const hasAnyCell = Object.values(cells).some((m) => m && Object.keys(m).length > 0);
  if (!ids.length || !hasAnyCell) {
    box.appendChild(el("div", { className: "empty-box", textContent: "No cross-leader head-to-head results available." }));
    return;
  }

  const nameMap = {};
  for (const r of DATA.leaders || []) {
    if (r.leader) nameMap[r.leader] = r.leader_name || r.leader;
  }

  const tbl = el("table", { className: "h2h-table" });
  const headRow = el("tr", null, [el("th", { className: "row-hdr", textContent: "Row \\ Col" })]);
  for (const cid of ids) {
    headRow.appendChild(el("th", { title: nameMap[cid] || cid, className: "mono", textContent: cid }));
  }
  headRow.appendChild(el("th", { textContent: "Row Avg" }));
  tbl.appendChild(el("thead", null, [headRow]));

  const tbody = el("tbody");
  for (const rid of ids) {
    const tr = el("tr", null, [
      el("th", { className: "row-hdr", title: rid }, [
        el("span", { style: { fontWeight: "700" }, textContent: nameMap[rid] || rid }),
        " ",
        nameMap[rid] && nameMap[rid] !== rid ? el("span", { className: "mono muted", style: { fontSize: "10.5px" }, textContent: rid }) : null,
      ]),
    ]);
    let wrSum = 0, wrCnt = 0;
    for (const cid of ids) {
      const entry = (cells[rid] && cells[rid][cid]) || null;
      if (rid === cid && (!entry || entry.wr === null || entry.wr === undefined)) {
        tr.appendChild(el("td", { className: "h2h-diag mono", textContent: "—" }));
        continue;
      }
      if (!entry || entry.wr === null || entry.wr === undefined) {
        tr.appendChild(el("td", { className: "h2h-cell muted", textContent: "—" }));
        continue;
      }
      if (rid !== cid) { wrSum += entry.wr; wrCnt += 1; }
      const tip = [
        `${nameMap[rid] || rid} (${rid}) vs ${nameMap[cid] || cid} (${cid})`,
        `Win Rate: ${fmtPct(entry.wr, 2)}`,
        entry.games !== null && entry.games !== undefined ? `Games: ${entry.games}` : null,
        entry.wins !== null && entry.wins !== undefined ? `Wins: ${entry.wins}` : null,
      ].filter(Boolean).join("\n");
      const td = el("td", {
        className: rid === cid ? "h2h-cell h2h-diag" : "h2h-cell",
        style: rid === cid ? null : { background: heatBg(entry.wr) },
      }, [
        document.createTextNode(fmtPct(entry.wr, 1)),
        entry.games !== null && entry.games !== undefined ? el("span", { className: "h2h-games", textContent: `n=${entry.games}` }) : null,
      ]);
      td.addEventListener("mouseenter", (e) => showTooltip(e, tip));
      td.addEventListener("mousemove", moveTooltip);
      td.addEventListener("mouseleave", hideTooltip);
      tr.appendChild(td);
    }
    const avg = wrCnt > 0 ? wrSum / wrCnt : null;
    tr.appendChild(el("td", { className: "num mono", style: { fontWeight: "700", color: wrColor(avg) }, textContent: fmtPct(avg, 1) }));
    tbody.appendChild(tr);
  }
  tbl.appendChild(tbody);
  box.appendChild(el("div", { className: "table-wrap" }, [tbl]));
}

function renderLeaderDecks() {
  const box = document.getElementById("leader-decks-container");
  if (!box) return;
  box.textContent = "";
  const leaders = DATA.leaders || [];
  if (!leaders.length) {
    box.appendChild(el("div", { className: "empty-box", textContent: "No leader decklists available." }));
    return;
  }

  leaders.forEach((row, i) => {
    const deckText = String(row.champion_deck_text || "");
    const copyBtn = el("button", {
      className: "btn btn-primary btn-sm",
      type: "button",
      textContent: "Copy Decklist",
      onClick: (e) => {
        e.preventDefault();
        e.stopPropagation();
        copyToClipboard(deckText, copyBtn, `Copied ${row.leader || "leader"} decklist!`);
      },
    });
    const actions = [copyBtn];
    if (isSafeRelHref(row.dashboard_rel_path)) {
      actions.push(
        el("a", {
          className: "btn btn-sm",
          href: String(row.dashboard_rel_path).trim(),
          textContent: "Full Report →",
          onClick: (e) => e.stopPropagation(),
        })
      );
    }

    const summary = el("summary", null, [
      el("div", { className: "toolbar" }, [
        el("span", { style: { fontWeight: "700" }, textContent: row.leader_name || row.leader || "Leader" }),
        row.leader && row.leader_name !== row.leader ? el("span", { className: "mono muted", style: { fontSize: "12px" }, textContent: row.leader }) : null,
        row.champion_id ? el("span", { className: "pill mono", textContent: row.champion_id }) : null,
        row.heldout_wr !== null && row.heldout_wr !== undefined
          ? el("span", { className: "pill pill-accent mono", textContent: `WR ${fmtPct(row.heldout_wr, 1)}` })
          : null,
      ]),
      el("div", { className: "toolbar" }, actions),
    ]);

    const pre = el("pre", {
      className: "raw-deck-pre",
      textContent: deckText || "(No champion_deck_text provided)",
    });

    const det = el("details", { className: "deck-acc" }, [
      summary,
      el("div", { className: "deck-acc-body" }, [pre]),
    ]);
    if (i === 0) det.open = true;
    box.appendChild(det);
  });

  const expandBtn = document.getElementById("expand-all-btn");
  const collapseBtn = document.getElementById("collapse-all-btn");
  if (expandBtn) {
    expandBtn.addEventListener("click", () => {
      box.querySelectorAll("details.deck-acc").forEach((d) => { d.open = true; });
    });
  }
  if (collapseBtn) {
    collapseBtn.addEventListener("click", () => {
      box.querySelectorAll("details.deck-acc").forEach((d) => { d.open = false; });
    });
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initLeaderboardSorting();
  renderLeaderboard();
  renderHeatmap();
  renderLeaderDecks();
});
"""


def generate_interactive_dashboard(
    summary_payload: dict[str, Any],
    out_path: Path,
    deck_sim_text: str,
) -> Path:
    """Generate a 100% self-contained offline interactive HTML dashboard for one leader."""
    leader_id = str(summary_payload.get("leader") or "UNKNOWN")
    leader_name = str(summary_payload.get("leader_name") or leader_id)
    display_leader = leader_name if leader_name == leader_id else f"{leader_name} ({leader_id})"
    preset = str(summary_payload.get("preset") or "—")
    format_name = str(summary_payload.get("format_name") or "")
    objective = str(summary_payload.get("objective") or "")
    champion_id = str(summary_payload.get("champion_id") or "—")
    champion_cards = summary_payload.get("champion_cards") or {}
    champion_profile = summary_payload.get("champion_profile") or {}
    validation = summary_payload.get("validation") or {}
    champ_val = validation.get("champion") or {}
    human_val = validation.get("human_baseline") or None
    vs_h = validation.get("vs_human_paired") or None
    replays = validation.get("replays") or []
    train_vs_blind = summary_payload.get("train_vs_blind")
    if train_vs_blind is None:
        train_vs_blind = validation.get("train_vs_blind")
    opponent_audit = summary_payload.get("opponent_audit")
    if opponent_audit is None:
        opponent_audit = validation.get("opponent_audit")
    counter_adaptation = summary_payload.get("counter_adaptation")
    if counter_adaptation is None:
        counter_adaptation = validation.get("counter_adaptation")
    search_mode = str(summary_payload.get("search_mode") or "")
    cvar_k = summary_payload.get("cvar_k")
    consistency_penalty = _safe_float(summary_payload.get("consistency_penalty"))
    multi_variant_opponents = summary_payload.get("multi_variant_opponents")
    resumed_from = summary_payload.get("resumed_from")
    human_diff = summary_payload.get("human_diff") or {}
    ppo_cycles = summary_payload.get("ppo_cycles") or []
    polish_log = summary_payload.get("polish_log") or []
    promoted_adapter = summary_payload.get("promoted_adapter")
    attribution_rows = summary_payload.get("attribution_rows") or []
    history = summary_payload.get("history") or []

    deck_rows, cut_rows = _build_deck_rows(champion_cards, attribution_rows, human_diff)

    human_wr = _safe_float(human_val.get("weighted_wr")) if isinstance(human_val, dict) else None
    champ_wr = _safe_float(champ_val.get("weighted_wr"))
    champ_se = _safe_float(champ_val.get("weighted_se"))
    ci_low = _safe_float(champ_val.get("ci95_low"))
    ci_high = _safe_float(champ_val.get("ci95_high"))
    total_games = _safe_int(champ_val.get("total_games"), 0)
    total_trunc = _safe_int(champ_val.get("total_truncated"), 0)

    # Hero KPI text blocks (all escaped via _esc)
    wr_main = _fmt_pct_val(champ_wr, decimals=2)
    wr_meta_parts = []
    if champ_se is not None:
        wr_meta_parts.append(f"±{champ_se * 100:.2f}% SE")
    if ci_low is not None and ci_high is not None:
        wr_meta_parts.append(f"95% CI [{ci_low * 100:.1f}%, {ci_high * 100:.1f}%]")
    wr_meta_parts.append(f"n={total_games} games ({total_trunc} trunc)")
    wr_meta_str = " • ".join(wr_meta_parts)

    if isinstance(vs_h, dict) and human_wr is not None:
        delta_wr = _safe_float(vs_h.get("delta_wr"))
        delta_cls = "pos" if (delta_wr or 0) > 0 else ("neg" if (delta_wr or 0) < 0 else "")
        human_main = _fmt_pct_val(delta_wr, decimals=2, signed=True)
        z_str = _fmt_z_val(vs_h.get("z_score"))
        overlap_str = (
            f" • Overlap {human_diff['overlap_pct'] * 100:.1f}%"
            if human_diff.get("has_human_baseline") and human_diff.get("overlap_pct") is not None
            else ""
        )
        human_meta = (
            f"vs {_fmt_pct_val(human_wr, 1)} • z={z_str} • "
            f"W/L {_safe_int(vs_h.get('wins_champion_only'))}/{_safe_int(vs_h.get('wins_human_only'))}"
            f"{overlap_str}"
        )
    else:
        delta_cls = "muted"
        human_main = "—"
        human_meta = "No human baseline available"

    if promoted_adapter:
        adapter_name = Path(str(promoted_adapter)).name or str(promoted_adapter)
        ppo_badge = '<span class="pill pill-pos">PROMOTED</span>'
        ppo_meta = f"Adapter: {_esc(adapter_name)}"
    elif ppo_cycles:
        promoted_cnt = sum(1 for pc in ppo_cycles if isinstance(pc, dict) and pc.get("promoted"))
        ppo_badge = f'<span class="pill pill-warn">{len(ppo_cycles)} cycles</span>'
        ppo_meta = f"{promoted_cnt} promoted • kept base/previous pilot"
    else:
        ppo_badge = '<span class="pill muted">Base Pilot</span>'
        ppo_meta = "No Stage-2 PPO LoRA promotion"

    unique_cards = _safe_int(champion_profile.get("unique_cards"), len(champion_cards))
    c2k = _safe_int(champion_profile.get("counter_2k"), 0)
    c1k = _safe_int(champion_profile.get("counter_1k"), 0)
    c0 = _safe_int(champion_profile.get("non_counter"), 0)
    triggers = _safe_int(champion_profile.get("triggers"), 0)
    total_cards = _safe_int(champion_profile.get("total"), sum(_safe_int(q) for q in champion_cards.values()))

    extra_badges = []
    if format_name:
        extra_badges.append(f'<span class="pill pill-purple">{_esc(format_name)}</span>')
    if search_mode:
        extra_badges.append(f'<span class="pill">{_esc(search_mode)}</span>')
    if objective:
        extra_badges.append(f'<span class="pill pill-accent">{_esc(objective)}</span>')
    if objective == "robust_core":
        if cvar_k is not None:
            extra_badges.append(f'<span class="pill mono">cvar_k={_safe_int(cvar_k)}</span>')
        if consistency_penalty is not None:
            extra_badges.append(f'<span class="pill mono">penalty={consistency_penalty:.3f}</span>')
    if multi_variant_opponents is not None:
        mv_lbl = "multi-variant" if multi_variant_opponents else "single-variant"
        extra_badges.append(f'<span class="pill">{_esc(mv_lbl)}</span>')
    if resumed_from:
        rf_base = Path(str(resumed_from)).name or str(resumed_from)
        extra_badges.append(
            f'<span class="pill pill-warn mono" title="{_esc(resumed_from)}">resumed: {_esc(rf_base)}</span>'
        )
    extra_badges_html = " ".join(extra_badges)

    # Optional v2 offline diagnostic sections
    blind_html = ""
    if isinstance(train_vs_blind, dict):
        tvb_train = _fmt_pct_val(train_vs_blind.get("train_wr"), decimals=2)
        tvb_blind = _fmt_pct_val(train_vs_blind.get("blind_wr"), decimals=2)
        tvb_gap_val = _safe_float(train_vs_blind.get("gap"))
        tvb_gap = _fmt_pct_val(tvb_gap_val, decimals=2, signed=True)
        tvb_gap_cls = (
            "neg"
            if (tvb_gap_val is not None and tvb_gap_val >= 0.05)
            else ("pos" if (tvb_gap_val is not None and tvb_gap_val <= 0.0) else "")
        )
        tvb_train_games = _safe_int(train_vs_blind.get("train_games"), 0)
        tvb_blind_games = _safe_int(train_vs_blind.get("blind_games"), 0)
        is_overfit = bool(train_vs_blind.get("overfit_warning")) or (
            tvb_gap_val is not None and tvb_gap_val >= 0.05
        )
        overfit_badge = (
            '<span class="pill pill-neg">Overfit Warning (≥5%)</span>'
            if is_overfit
            else '<span class="pill pill-pos">Generalization OK</span>'
        )
        blind_html = (
            '<section class="card" id="blind-generalization">'
            '<div class="section-head"><div>'
            '<h2 class="section-title">Blind Generalization</h2>'
            '<div class="section-sub">Paired comparison between seen train opponent lists and held-out blind variants.</div>'
            f'</div>{overfit_badge}</div>'
            '<div class="kpi-grid">'
            '<div class="kpi-box"><div class="kpi-label">Train Variants WR</div>'
            f'<div class="kpi-value">{_esc(tvb_train)}</div>'
            f'<div class="kpi-meta">{tvb_train_games} games</div></div>'
            '<div class="kpi-box"><div class="kpi-label">Blind Variants WR</div>'
            f'<div class="kpi-value">{_esc(tvb_blind)}</div>'
            f'<div class="kpi-meta">{tvb_blind_games} games</div></div>'
            '<div class="kpi-box"><div class="kpi-label">Gap (Train − Blind)</div>'
            f'<div class="kpi-value {tvb_gap_cls}">{_esc(tvb_gap)}</div>'
            '<div class="kpi-meta">Threshold: +5.0% warning</div></div>'
            '<div class="kpi-box"><div class="kpi-label">Status</div>'
            f'<div class="kpi-value" style="font-size:18px; padding-top:4px;">{overfit_badge}</div>'
            f'<div class="kpi-meta">Seeds: {_safe_int(train_vs_blind.get("seeds"), tvb_train_games)}</div></div>'
            "</div></section>"
        )

    audit_html = ""
    if isinstance(opponent_audit, dict) and (
        opponent_audit.get("rows") or opponent_audit.get("total_opponents")
    ):
        audit_rows = opponent_audit.get("rows") or []
        spec_cnt = _safe_int(opponent_audit.get("specialist_count"), 0)
        tot_opps = _safe_int(opponent_audit.get("total_opponents"), len(audit_rows))
        spec_cls = "pill-pos" if opponent_audit.get("all_specialists") else "pill-warn"
        status_cls_map = {
            "ok": "pill-pos",
            "no_specialist": "pill-warn",
            "weak_opponent_warning": "pill-warn",
            "hard_matchup": "pill-neg",
        }
        audit_trs: list[str] = []
        for row in audit_rows:
            if not isinstance(row, dict):
                continue
            status_val = str(row.get("status") or "ok")
            st_cls = status_cls_map.get(status_val, "")
            spec_pill = (
                '<span class="pill pill-pos">Yes</span>'
                if row.get("has_specialist")
                else '<span class="pill pill-warn">No</span>'
            )
            wt_val = _safe_float(row.get("weight"))
            audit_trs.append(
                "<tr>"
                f"<td>{_esc(row.get('opponent_name') or row.get('opponent_id') or '')} "
                f'<span class="mono muted" style="font-size:11.5px;">{_esc(row.get("opponent_id") or "")}</span></td>'
                f'<td class="mono">{_esc(row.get("leader") or "")}</td>'
                f'<td class="num mono">{_esc(_fmt_pct_val(wt_val, 1))}</td>'
                f"<td>{spec_pill}</td>"
                f'<td class="num mono">{_esc(_fmt_pct_val(row.get("champ_wr"), 1))}</td>'
                f'<td class="num mono">{_esc(_fmt_pct_val(row.get("human_wr"), 1))}</td>'
                f'<td class="num mono">{_safe_int(row.get("games"), 0)}</td>'
                f'<td><span class="pill {st_cls}">{_esc(status_val)}</span></td>'
                "</tr>"
            )
        audit_html = (
            '<section class="card" id="opponent-audit">'
            '<div class="section-head"><div>'
            '<h2 class="section-title">Opponent Strength Audit</h2>'
            '<div class="section-sub">Specialist adapter coverage and baseline opponent strength diagnostics.</div>'
            f'</div><span class="pill {spec_cls} mono">Specialists: {spec_cnt}/{tot_opps}</span></div>'
            '<div class="table-wrap"><table><thead><tr>'
            '<th>Opponent</th><th>Leader</th><th class="num">Weight</th><th>Specialist</th>'
            '<th class="num">Champ WR</th><th class="num">Human WR</th><th class="num">Games</th><th>Status</th>'
            f'</tr></thead><tbody>{"".join(audit_trs)}</tbody></table></div></section>'
        )

    counter_adapt_html = ""
    if isinstance(counter_adaptation, dict) and (
        counter_adaptation.get("rows") or counter_adaptation.get("tested", 0)
    ):
        ca_rows = counter_adaptation.get("rows") or []
        ca_trs: list[str] = []
        for row in ca_rows:
            if not isinstance(row, dict):
                continue
            ca_d = _safe_float(row.get("delta_wr"))
            ca_cls = "pos" if (ca_d or 0) > 0 else ("neg" if (ca_d or 0) < 0 else "muted")
            ca_trs.append(
                "<tr>"
                f"<td>{_esc(row.get('opponent_name') or row.get('opponent_id') or '')} "
                f'<span class="mono muted" style="font-size:11.5px;">{_esc(row.get("opponent_id") or "")}</span></td>'
                f'<td class="mono">{_esc(row.get("leader") or "")}</td>'
                f'<td class="num mono">{_esc(_fmt_pct_val(row.get("before_wr"), 1))}</td>'
                f'<td class="num mono">{_esc(_fmt_pct_val(row.get("after_wr"), 1))}</td>'
                f'<td class="num mono {ca_cls}">{_esc(_fmt_pct_val(ca_d, 2, signed=True))}</td>'
                f'<td class="num mono">{_safe_int(row.get("games"), 0)}</td>'
                "</tr>"
            )
        counter_adapt_html = (
            '<section class="card" id="counter-adaptation">'
            '<div class="section-head"><div>'
            '<h2 class="section-title">Counter-Adaptation Stress Test</h2>'
            '<div class="section-sub">Champion win rate before and after opponents receive targeted PPO counter-training.</div>'
            f'</div><span class="pill mono">Tested: {_safe_int(counter_adaptation.get("tested"), len(ca_rows))}</span></div>'
            '<div class="table-wrap"><table><thead><tr>'
            '<th>Opponent</th><th>Leader</th><th class="num">Before WR</th>'
            '<th class="num">After WR</th><th class="num">ΔWR</th><th class="num">Games</th>'
            f'</tr></thead><tbody>{"".join(ca_trs)}</tbody></table></div></section>'
        )

    # Optional Stage-2 PPO cycles + Polish log card
    training_log_html = ""
    if ppo_cycles or polish_log:
        items_html: list[str] = []
        for idx, pc in enumerate(ppo_cycles):
            if not isinstance(pc, dict):
                continue
            status_cls = "pill-pos" if pc.get("promoted") else "pill-warn"
            status_lbl = "PROMOTED" if pc.get("promoted") else "KEPT"
            d_str = _fmt_pct_val(pc.get("pilot_delta_wr"), decimals=2, signed=True)
            z_s = _fmt_z_val(pc.get("pilot_delta_z"))
            pairs = _safe_int(pc.get("pilot_pairs"), 0)
            items_html.append(
                f"<tr><td>Cycle {idx + 1}</td>"
                f'<td><span class="pill {status_cls}">{status_lbl}</span></td>'
                f'<td class="num mono">{_esc(d_str)}</td>'
                f'<td class="num mono">{_esc(z_s)}</td>'
                f'<td class="num mono">{pairs}</td></tr>'
            )
        ppo_section = ""
        if items_html:
            ppo_section = (
                '<div class="table-wrap" style="margin-top:8px;">'
                "<table><thead><tr><th>Stage-2 Cycle</th><th>Status</th>"
                '<th class="num">Pilot ΔWR</th><th class="num">z</th>'
                f'<th class="num">Pairs</th></tr></thead><tbody>{"".join(items_html)}</tbody></table></div>'
            )
        polish_note = (
            f'<div class="section-sub" style="margin-top:10px;">'
            f"Greedy Coordinate Polish steps logged: <strong>{len(polish_log)}</strong></div>"
            if polish_log
            else ""
        )
        training_log_html = (
            '<section class="card" id="training-log">'
            '<div class="section-head"><div>'
            '<h2 class="section-title">Stage-2 PPO + LoRA &amp; Polish Log</h2>'
            '<div class="section-sub">Paired promotion gate summaries across co-evolution cycles.</div>'
            "</div></div>"
            f"{ppo_section}{polish_note}</section>"
        )

    embedded = {
        "leader": leader_id,
        "leader_name": leader_name,
        "preset": preset,
        "champion_id": champion_id,
        "deck_sim_text": deck_sim_text,
        "deck_rows": deck_rows,
        "cut_rows": cut_rows,
        "matchups": champ_val.get("per_matchup") or [],
        "attribution_rows": attribution_rows,
        "history": history,
        "human_wr": human_wr,
        "champion_profile": champion_profile,
        "human_profile": human_diff.get("human_profile"),
        "human_diff": human_diff,
        "train_vs_blind": train_vs_blind,
        "opponent_audit": opponent_audit,
        "counter_adaptation": counter_adaptation,
        "replays": replays,
    }
    embedded_json = _safe_json_for_script(embedded)

    overlap_sub = (
        f"Overlap vs Human: {human_diff['overlap_pct'] * 100:.1f}% "
        f"({_safe_int(human_diff.get('shared_cards'))}/50 shared cards)"
        if human_diff.get("has_human_baseline") and human_diff.get("overlap_pct") is not None
        else "AI Champion minus Human Baseline copy counts."
    )

    page_html = f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_esc(display_leader)} — OPTCG Deck Optimizer Dashboard</title>
  <style>{_COMMON_CSS}</style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <span class="brand-mark">OP</span>
        <span>OPTCG Deck Optimizer</span>
        <span class="pill mono">{_esc(leader_id)}</span>
      </div>
      <nav class="nav-links" aria-label="Section navigation">
        <a href="#decklist">Decklist</a>
        <a href="#matchups">Matchups</a>
        <a href="#charts">Charts</a>
        <a href="#attribution">Attribution</a>
        <a href="#replays">Replays</a>
        <button id="theme-toggle" class="btn btn-sm" type="button">Light Mode</button>
      </nav>
    </div>
  </header>

  <main class="container">
    <section class="card" id="overview">
      <div class="hero-header">
        <div>
          <h1 class="hero-title">{_esc(display_leader)}</h1>
          <div class="hero-subtitle">
            <span>Champion <span class="pill mono">{_esc(champion_id)}</span></span>
            <span>Preset <span class="pill pill-accent">{_esc(preset)}</span></span>
            {extra_badges_html}
          </div>
        </div>
        <div class="toolbar">
          <a class="btn" href="#decklist">Jump to 50-Card List</a>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">Held-Out Meta Win Rate</div>
          <div class="kpi-value">{_esc(wr_main)}</div>
          <div class="kpi-meta">{_esc(wr_meta_str)}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Paired Δ vs Human</div>
          <div class="kpi-value {delta_cls}">{_esc(human_main)}</div>
          <div class="kpi-meta">{_esc(human_meta)}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Stage-2 PPO LoRA</div>
          <div class="kpi-value" style="font-size:18px; padding-top:4px;">{ppo_badge}</div>
          <div class="kpi-meta">{ppo_meta}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Deck Profile ({total_cards} cards)</div>
          <div class="pill-row">
            <span class="pill pill-accent mono">{unique_cards} uniq</span>
            <span class="pill pill-pos mono">2k: {c2k}</span>
            <span class="pill mono">1k: {c1k}</span>
            <span class="pill mono">0: {c0}</span>
            <span class="pill pill-warn mono">Trig: {triggers}</span>
          </div>
        </div>
      </div>
    </section>

    {blind_html}

    <section class="card" id="decklist">
      <div class="section-head">
        <div>
          <h2 class="section-title">Champion 50-Card Decklist</h2>
          <div class="section-sub">Grouped by category and cost, with copy-count deltas vs Human Baseline.</div>
        </div>
        <div class="toolbar">
          <button id="toggle-raw-btn" class="btn" type="button">Show Import Text</button>
          <button id="copy-deck-btn" class="btn btn-primary" type="button">Copy Decklist</button>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="num">Qty</th>
              <th>Card ID</th>
              <th>Name</th>
              <th class="num">Cost</th>
              <th class="num">Counter</th>
              <th class="num">vs Human</th>
            </tr>
          </thead>
          <tbody id="deck-tbody"></tbody>
        </table>
      </div>
      <div id="cut-strip" class="cut-strip hidden">
        <div class="cut-strip-title">Cut vs Human Baseline (0 copies in Champion)</div>
        <div id="cut-pills" class="pill-row"></div>
      </div>
      <pre id="raw-deck-pre" class="raw-deck-pre hidden"></pre>
    </section>

    <section class="card" id="matchups">
      <div class="section-head">
        <div>
          <h2 class="section-title">Matchup Matrix</h2>
          <div class="section-sub">Click column headers to sort. Split by Going 1st (P1) vs Going 2nd (P2).</div>
        </div>
        <span class="pill mono">{len(champ_val.get("per_matchup") or [])} matchups</span>
      </div>
      <div class="table-wrap">
        <table id="matchup-table">
          <thead>
            <tr>
              <th class="sortable" data-col="opponent_name">Opponent<span class="sort-arrow">⇅</span></th>
              <th class="sortable num" data-col="weight">Weight<span class="sort-arrow">▼</span></th>
              <th class="sortable num" data-col="games">Games<span class="sort-arrow">⇅</span></th>
              <th class="sortable num" data-col="win_rate">Overall WR<span class="sort-arrow">⇅</span></th>
              <th class="sortable num" data-col="p1_win_rate">Going 1st (P1)<span class="sort-arrow">⇅</span></th>
              <th class="sortable num" data-col="p2_win_rate">Going 2nd (P2)<span class="sort-arrow">⇅</span></th>
            </tr>
          </thead>
          <tbody id="matchup-tbody"></tbody>
        </table>
      </div>
    </section>

    {audit_html}

    {counter_adapt_html}

    <section class="card" id="charts">
      <div class="section-head">
        <div>
          <h2 class="section-title">Interactive Performance &amp; Profile Charts</h2>
          <div class="section-sub">Hover over points or bars for exact numbers. Pure inline SVG — zero external libraries.</div>
        </div>
      </div>
      <div class="charts-grid">
        <div class="chart-panel chart-full">
          <h3 class="chart-title">Evolution Win-Rate Curve</h3>
          <div class="chart-sub">Generation best WR with 95% CI band, population mean, human baseline, and stage markers.</div>
          <div id="chart-evo" class="chart-svg-box"></div>
          <div class="chart-legend">
            <span class="legend-item"><span class="legend-swatch" style="background:var(--accent)"></span>Best WR + 95% CI</span>
            <span class="legend-item"><span class="legend-swatch" style="background:var(--pos)"></span>Population Mean</span>
            <span class="legend-item"><span class="legend-swatch" style="background:var(--warn)"></span>Human Baseline</span>
            <span class="legend-item"><span class="legend-swatch" style="background:var(--neg)"></span>Stage Transition</span>
          </div>
        </div>

        <div class="chart-panel">
          <h3 class="chart-title">Cost Curve Comparison</h3>
          <div class="chart-sub">Main-deck card distribution by cost (AI Champion vs Human).</div>
          <div id="chart-cost" class="chart-svg-box"></div>
          <div class="chart-legend">
            <span class="legend-item"><span class="legend-swatch box" style="background:var(--accent)"></span>AI Champion</span>
            <span class="legend-item"><span class="legend-swatch box" style="background:var(--muted)"></span>Human Baseline</span>
          </div>
        </div>

        <div class="chart-panel">
          <h3 class="chart-title">Counter &amp; Trigger Breakdown</h3>
          <div class="chart-sub">Defensive profile counts (AI Champion vs Human).</div>
          <div id="chart-counter" class="chart-svg-box"></div>
          <div class="chart-legend">
            <span class="legend-item"><span class="legend-swatch box" style="background:var(--accent)"></span>AI Champion</span>
            <span class="legend-item"><span class="legend-swatch box" style="background:var(--muted)"></span>Human Baseline</span>
          </div>
        </div>

        <div class="chart-panel chart-full">
          <h3 class="chart-title">Human vs AI Diff (Copy Count Delta)</h3>
          <div class="chart-sub">{_esc(overlap_sub)}</div>
          <div id="chart-diff" class="chart-svg-box"></div>
          <div class="chart-legend">
            <span class="legend-item"><span class="legend-swatch box" style="background:var(--pos)"></span>Added by AI (+Δ)</span>
            <span class="legend-item"><span class="legend-swatch box" style="background:var(--neg)"></span>Cut by AI (−Δ)</span>
          </div>
        </div>
      </div>
    </section>

    <section class="card" id="attribution">
      <div class="section-head">
        <div>
          <h2 class="section-title">Card Attribution &amp; Ablation</h2>
          <div class="section-sub">Filter by role or search by Card ID, Name, Category, or Matchup. Click headers to sort.</div>
        </div>
        <div class="toolbar">
          <div id="attr-role-filters" class="pill-row" role="group" aria-label="Filter by card role">
            <button type="button" class="btn btn-sm btn-primary" data-role="all">All</button>
            <button type="button" class="btn btn-sm" data-role="core">Core</button>
            <button type="button" class="btn btn-sm" data-role="flex">Flex</button>
            <button type="button" class="btn btn-sm" data-role="tech">Tech</button>
            <button type="button" class="btn btn-sm" data-role="weak">Weak</button>
          </div>
          <input id="attr-search" class="search-input" type="search" placeholder="Filter card ID, name, or category…" aria-label="Filter card attribution">
          <span id="attr-count" class="pill mono">0 cards</span>
        </div>
      </div>
      <div class="table-wrap">
        <table id="attr-table">
          <thead>
            <tr>
              <th class="sortable" data-col="card_id">Card ID<span class="sort-arrow">⇅</span></th>
              <th class="sortable" data-col="name">Name<span class="sort-arrow">⇅</span></th>
              <th class="sortable" data-col="category">Category<span class="sort-arrow">⇅</span></th>
              <th class="sortable" data-col="role_label_zh">Role<span class="sort-arrow">⇅</span></th>
              <th class="sortable num" data-col="copies">Qty<span class="sort-arrow">⇅</span></th>
              <th class="sortable num" data-col="ablation_delta_wr">Ablation ΔWR<span class="sort-arrow">▼</span></th>
              <th class="sortable num" data-col="ablation_z">z<span class="sort-arrow">⇅</span></th>
              <th class="sortable" data-col="top_matchup_delta">Top Matchup<span class="sort-arrow">⇅</span></th>
              <th class="sortable num" data-col="opening_wr">Open WR<span class="sort-arrow">⇅</span></th>
              <th class="sortable num" data-col="drawn_wr">Drawn WR<span class="sort-arrow">⇅</span></th>
              <th class="sortable num" data-col="played_wr">Played WR<span class="sort-arrow">⇅</span></th>
              <th class="sortable num" data-col="play_rate">Play Rate<span class="sort-arrow">⇅</span></th>
            </tr>
          </thead>
          <tbody id="attr-tbody"></tbody>
        </table>
      </div>
    </section>

    {training_log_html}

    <section class="card" id="replays">
      <div class="section-head">
        <div>
          <h2 class="section-title">Representative Replays</h2>
          <div class="section-sub">Load any local <span class="mono">.jsonl</span> replay file in the Open OPTCG web viewer.</div>
        </div>
        <a class="btn btn-primary" href="{_esc(REPLAY_VIEWER_URL)}" target="_blank" rel="noopener noreferrer">Open Replay Viewer ↗</a>
      </div>
      <div id="replays-container"></div>
    </section>

    <footer class="footer-note">Self-contained offline report • Generated by optcg-deck-optimizer</footer>
  </main>

  <div id="svg-tooltip" class="svg-tooltip" role="tooltip"></div>
  <div id="toast" class="toast" role="status" aria-live="polite"></div>

  <script id="dashboard-data" type="application/json">{embedded_json}</script>
  <script>{_COMMON_JS_HELPERS}{_SINGLE_DASHBOARD_JS}</script>
</body>
</html>
"""
    return _atomic_write_text(out_path, page_html)


def generate_multi_leader_dashboard(
    multi_summary: dict[str, Any],
    out_path: Path,
) -> Path:
    """Generate a 100% self-contained offline multi-leader leaderboard & H2H heatmap dashboard."""
    top_format = str(multi_summary.get("format_name") or "")
    preset = str(multi_summary.get("preset") or "")
    top_objective = str(multi_summary.get("objective") or "")
    dyn_rounds = multi_summary.get("dynamic_meta_rounds")
    title = str(multi_summary.get("title") or "OPTCG Multi-Leader Meta Dashboard")

    raw_leaders = multi_summary.get("leaders") or []
    leaders_norm: list[dict[str, Any]] = []
    for item in raw_leaders:
        if not isinstance(item, dict):
            continue
        lid = str(item.get("leader") or item.get("leader_id") or "")
        lname = str(item.get("leader_name") or lid or "Unknown")
        vs_h_delta = item.get("vs_human_delta")
        if vs_h_delta is None and isinstance(item.get("vs_human_paired"), dict):
            vs_h_delta = item["vs_human_paired"].get("delta_wr")
        rel_href = _safe_rel_href(item.get("dashboard_rel_path"))
        leaders_norm.append(
            {
                "leader": lid,
                "leader_name": lname,
                "champion_id": str(item.get("champion_id") or ""),
                "champion_deck_text": str(item.get("champion_deck_text") or ""),
                "heldout_wr": _safe_float(item.get("heldout_wr")),
                "heldout_se": _safe_float(item.get("heldout_se")),
                "ci95_low": _safe_float(item.get("ci95_low")),
                "ci95_high": _safe_float(item.get("ci95_high")),
                "vs_human_delta": _safe_float(vs_h_delta),
                "objective": str(item.get("objective") or top_objective or ""),
                "dashboard_rel_path": rel_href,
                "format_name": str(item.get("format_name") or top_format or ""),
            }
        )

    leader_order = [r["leader"] for r in leaders_norm if r["leader"]]
    h2h_norm = _normalize_h2h(multi_summary.get("head_to_head"), leader_order)

    # Summary KPIs
    scored = [r for r in leaders_norm if r["heldout_wr"] is not None and math.isfinite(r["heldout_wr"])]
    if scored:
        top_row = max(scored, key=lambda r: r["heldout_wr"])
        best_wr_str = _fmt_pct_val(top_row["heldout_wr"], 1)
        best_leader_sub = (
            top_row["leader_name"]
            if top_row["leader_name"] == top_row["leader"]
            else f"{top_row['leader_name']} ({top_row['leader']})"
        )
        mean_wr_str = _fmt_pct_val(sum(r["heldout_wr"] for r in scored) / len(scored), 1)
    else:
        best_wr_str = "—"
        best_leader_sub = "No evaluated leaders"
        mean_wr_str = "—"

    h2h_games = 0
    h2h_pairs = 0
    for r_id, row_map in h2h_norm["cells"].items():
        for c_id, cell in row_map.items():
            if r_id != c_id and cell.get("wr") is not None:
                h2h_pairs += 1
                if cell.get("games"):
                    h2h_games += int(cell["games"])

    meta_badges = []
    if top_format:
        meta_badges.append(f'<span class="pill pill-purple">{_esc(top_format)}</span>')
    if preset:
        meta_badges.append(f'<span class="pill pill-accent">{_esc(preset)}</span>')
    if top_objective:
        meta_badges.append(f'<span class="pill">{_esc(top_objective)}</span>')
    if dyn_rounds is not None:
        meta_badges.append(f'<span class="pill pill-warn">Meta Rounds: {_safe_int(dyn_rounds)}</span>')
    meta_badges_html = " ".join(meta_badges)

    embedded = {
        "title": title,
        "format_name": top_format,
        "preset": preset,
        "objective": top_objective,
        "dynamic_meta_rounds": dyn_rounds,
        "leaders": leaders_norm,
        "head_to_head": h2h_norm,
    }
    embedded_json = _safe_json_for_script(embedded)

    page_html = f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_esc(title)}</title>
  <style>{_COMMON_CSS}</style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <span class="brand-mark">OP</span>
        <span>{_esc(title)}</span>
      </div>
      <nav class="nav-links" aria-label="Section navigation">
        <a href="#leaderboard">Leaderboard</a>
        <a href="#head-to-head">Head-to-Head</a>
        <a href="#leader-decks">Decklists</a>
        <button id="theme-toggle" class="btn btn-sm" type="button">Light Mode</button>
      </nav>
    </div>
  </header>

  <main class="container">
    <section class="card" id="overview">
      <div class="hero-header">
        <div>
          <h1 class="hero-title">{_esc(title)}</h1>
          <div class="hero-subtitle">{meta_badges_html or '<span class="muted">Cross-leader evaluation summary</span>'}</div>
        </div>
      </div>
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">Leaders Evaluated</div>
          <div class="kpi-value">{len(leaders_norm)}</div>
          <div class="kpi-meta">{len(scored)} with held-out WR</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Top Held-Out WR</div>
          <div class="kpi-value pos">{_esc(best_wr_str)}</div>
          <div class="kpi-meta">{_esc(best_leader_sub)}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Mean Field WR</div>
          <div class="kpi-value">{_esc(mean_wr_str)}</div>
          <div class="kpi-meta">Across scored champions</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">H2H Matrix Cells</div>
          <div class="kpi-value">{h2h_pairs}</div>
          <div class="kpi-meta">{h2h_games} total directional games</div>
        </div>
      </div>
    </section>

    <section class="card" id="leaderboard">
      <div class="section-head">
        <div>
          <h2 class="section-title">Champion Leaderboard</h2>
          <div class="section-sub">Click headers to sort leaders and jump directly to each individual dashboard.</div>
        </div>
      </div>
      <div class="table-wrap">
        <table id="lb-table">
          <thead>
            <tr>
              <th class="sortable" data-col="leader_name">Leader<span class="sort-arrow">⇅</span></th>
              <th class="sortable" data-col="champion_id">Champion ID<span class="sort-arrow">⇅</span></th>
              <th>Format</th>
              <th class="sortable num" data-col="heldout_wr">Held-Out WR<span class="sort-arrow">▼</span></th>
              <th class="sortable num" data-col="vs_human_delta">vs Human Δ<span class="sort-arrow">⇅</span></th>
              <th>Objective</th>
              <th class="num">Report</th>
            </tr>
          </thead>
          <tbody id="lb-tbody"></tbody>
        </table>
      </div>
    </section>

    <section class="card" id="head-to-head">
      <div class="section-head">
        <div>
          <h2 class="section-title">Cross-Leader Head-to-Head Heatmap</h2>
          <div class="section-sub">Cell shows Row Leader win rate vs Column Leader. Hover any cell for exact stats.</div>
        </div>
        <div class="chart-legend" style="margin-top:0;">
          <span class="legend-item"><span class="legend-swatch box" style="background:rgba(239,68,68,0.65)"></span>&lt; 45%</span>
          <span class="legend-item"><span class="legend-swatch box" style="background:var(--surface-3)"></span>50%</span>
          <span class="legend-item"><span class="legend-swatch box" style="background:rgba(16,185,129,0.65)"></span>&gt; 55%</span>
        </div>
      </div>
      <div id="h2h-container"></div>
    </section>

    <section class="card" id="leader-decks">
      <div class="section-head">
        <div>
          <h2 class="section-title">Champion 50-Card Decklists</h2>
          <div class="section-sub">Expand any leader to inspect or 1-click copy the simulator-ready import text.</div>
        </div>
        <div class="toolbar">
          <button id="expand-all-btn" class="btn btn-sm" type="button">Expand All</button>
          <button id="collapse-all-btn" class="btn btn-sm" type="button">Collapse All</button>
        </div>
      </div>
      <div id="leader-decks-container"></div>
    </section>

    <footer class="footer-note">Self-contained offline multi-leader report • Generated by optcg-deck-optimizer</footer>
  </main>

  <div id="svg-tooltip" class="svg-tooltip" role="tooltip"></div>
  <div id="toast" class="toast" role="status" aria-live="polite"></div>

  <script id="multi-data" type="application/json">{embedded_json}</script>
  <script>{_COMMON_JS_HELPERS}{_MULTI_DASHBOARD_JS}</script>
</body>
</html>
"""
    return _atomic_write_text(out_path, page_html)
