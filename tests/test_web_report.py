"""Tests for offline self-contained interactive HTML dashboards (web_report.py)."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from optcg_opt.web_report import (
    generate_interactive_dashboard,
    generate_multi_leader_dashboard,
)

XSS_SCRIPT = '<script>alert("xss")</script>'
XSS_BREAKOUT = "</script><img onerror=1>"

_EXTERNAL_SRC_RE = re.compile(
    r"""<(?:script|img|iframe|source)\b[^>]*\bsrc\s*=\s*["']?(?:https?:)?//""",
    re.IGNORECASE,
)
_EXTERNAL_LINK_RE = re.compile(
    r"""<link\b[^>]*\bhref\s*=\s*["']?(?:https?:)?//""",
    re.IGNORECASE,
)
_CSS_EXTERNAL_IMPORT_RE = re.compile(
    r"""@import\s+(?:url\()?["']?(?:https?:)?//""",
    re.IGNORECASE,
)
_JSON_SCRIPT_RE = re.compile(
    r"""<script\s+id="(?P<id>[^"]+)"\s+type="application/json">(?P<body>.*?)</script>""",
    re.DOTALL,
)
_JS_SCRIPT_RE = re.compile(
    r"""<script>(?P<body>.*?)</script>""",
    re.DOTALL,
)


def _assert_offline_and_valid_html(html_text: str, out_path: Path) -> None:
    assert out_path.is_file()
    assert out_path.stat().st_size > 1000
    assert "<!DOCTYPE html>" in html_text
    assert "</html>" in html_text
    assert not _EXTERNAL_SRC_RE.search(html_text), "Found external src= asset URL"
    assert not _EXTERNAL_LINK_RE.search(html_text), "Found external <link href=> URL"
    assert not _CSS_EXTERNAL_IMPORT_RE.search(html_text), "Found external CSS @import"
    assert "innerHTML" not in html_text, "DOM insertion must avoid innerHTML"
    # No lingering .tmp artifacts
    tmp_files = list(out_path.parent.glob("*.tmp"))
    assert tmp_files == []


def _assert_js_syntax_valid(html_text: str, tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        return
    scripts = _JS_SCRIPT_RE.findall(html_text)
    assert len(scripts) >= 1
    for i, js in enumerate(scripts):
        js_file = tmp_path / f"_check_{i}.js"
        js_file.write_text(js, encoding="utf-8")
        proc = subprocess.run(
            [node, "--check", str(js_file)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"JS syntax error: {proc.stderr}"


def _extract_json_payload(html_text: str, script_id: str) -> dict[str, Any]:
    for m in _JSON_SCRIPT_RE.finditer(html_text):
        if m.group("id") == script_id:
            return json.loads(m.group("body"))
    raise AssertionError(f"JSON script #{script_id} not found")


def _sample_summary_payload() -> dict[str, Any]:
    return {
        "leader": "OP18-060",
        "leader_name": "Test Leader",
        "preset": "balanced",
        "format_name": "standard",
        "objective": "weighted",
        "champion_id": "abc12345",
        "champion_cards": {
            "OP18-001": 4,
            "OP18-002": 4,
            "OP18-010": 2,
        },
        "champion_profile": {
            "total": 10,
            "unique_cards": 3,
            "curve": {"1": 4, "3": 4, "5": 2},
            "categories": {"character": 8, "event": 2},
            "counter_2k": 4,
            "counter_1k": 4,
            "non_counter": 2,
            "triggers": 2,
        },
        "validation": {
            "champion": {
                "weighted_wr": 0.5625,
                "weighted_se": 0.021,
                "ci95_low": 0.521,
                "ci95_high": 0.604,
                "total_games": 400,
                "total_truncated": 2,
                "per_matchup": [
                    {
                        "opponent_id": "OP13-004#0",
                        "opponent_name": "Sabo (R/B)",
                        "weight": 0.6,
                        "is_mirror": False,
                        "games": 240,
                        "wins": 140,
                        "win_rate": 140 / 240,
                        "p1_games": 120,
                        "p1_wins": 74,
                        "p1_win_rate": 74 / 120,
                        "p2_games": 120,
                        "p2_wins": 66,
                        "p2_win_rate": 66 / 120,
                        "truncated": 1,
                    },
                    {
                        "opponent_id": "OP18-060#mirror",
                        "opponent_name": "Mirror",
                        "weight": 0.4,
                        "is_mirror": True,
                        "games": 160,
                        "wins": 85,
                        "win_rate": 85 / 160,
                        "p1_games": 80,
                        "p1_wins": 45,
                        "p1_win_rate": 45 / 80,
                        "p2_games": 80,
                        "p2_wins": 40,
                        "p2_win_rate": 40 / 80,
                        "truncated": 1,
                    },
                ],
            },
            "human_baseline": {
                "weighted_wr": 0.5125,
                "weighted_se": 0.022,
                "ci95_low": 0.469,
                "ci95_high": 0.556,
                "total_games": 400,
                "total_truncated": 0,
                "per_matchup": [],
            },
            "vs_human_paired": {
                "delta_wr": 0.05,
                "se": 0.018,
                "z_score": 2.78,
                "ci95_low": 0.015,
                "ci95_high": 0.085,
                "n_pairs": 400,
                "wins_champion_only": 60,
                "wins_human_only": 40,
            },
            "replays": [
                {
                    "filename": "win_vs_sabo_p1.jsonl",
                    "opponent_id": "OP13-004#0",
                    "opponent_name": "Sabo (R/B)",
                    "cand_seat": "p1",
                    "won": True,
                    "turns": 8,
                },
                {
                    "filename": "loss_vs_mirror_p2.jsonl",
                    "opponent_id": "OP18-060#mirror",
                    "opponent_name": "Mirror",
                    "cand_seat": "p2",
                    "won": False,
                    "turns": 10,
                },
            ],
        },
        "human_diff": {
            "has_human_baseline": True,
            "shared_cards": 8,
            "overlap_pct": 0.16,
            "champion_profile": {
                "curve": {"1": 4, "3": 4, "5": 2},
                "counter_2k": 4,
                "counter_1k": 4,
                "non_counter": 2,
                "triggers": 2,
            },
            "human_profile": {
                "curve": {"1": 2, "3": 4, "4": 2, "5": 2},
                "counter_2k": 2,
                "counter_1k": 6,
                "non_counter": 2,
                "triggers": 1,
            },
            "diff_rows": [
                {
                    "card_id": "OP18-001",
                    "name": "Alpha Searcher",
                    "human_copies": 2,
                    "champion_copies": 4,
                    "delta": 2,
                },
                {
                    "card_id": "OP18-099",
                    "name": "Cut Card",
                    "human_copies": 2,
                    "champion_copies": 0,
                    "delta": -2,
                },
            ],
        },
        "ppo_cycles": [
            {
                "promoted": True,
                "pilot_delta_wr": 0.035,
                "pilot_delta_se": 0.014,
                "pilot_delta_z": 2.5,
                "pilot_pairs": 200,
            }
        ],
        "polish_log": [{"step": 1, "accepted": True}],
        "promoted_adapter": "/tmp/adapters/cycle1_lora.pt",
        "attribution_rows": [
            {
                "card_id": "OP18-001",
                "name": "Alpha Searcher",
                "category": "character",
                "cost": 1,
                "counter": 2000,
                "copies": 4,
                "ablation_replacement": "OP18-099",
                "ablation_delta_wr": 0.031,
                "ablation_se": 0.011,
                "ablation_z": 2.82,
                "opening_games": 120,
                "opening_wr": 0.61,
                "drawn_games": 200,
                "drawn_wr": 0.58,
                "played_games": 180,
                "played_wr": 0.59,
                "play_rate": 0.45,
            },
            {
                "card_id": "OP18-002",
                "name": "Midrange Body",
                "category": "character",
                "cost": 3,
                "counter": 1000,
                "copies": 4,
                "ablation_replacement": "OP18-099",
                "ablation_delta_wr": 0.012,
                "ablation_se": 0.01,
                "ablation_z": 1.2,
                "opening_games": 90,
                "opening_wr": 0.55,
                "drawn_games": 170,
                "drawn_wr": 0.54,
                "played_games": 150,
                "played_wr": 0.56,
                "play_rate": 0.375,
            },
            {
                "card_id": "OP18-010",
                "name": "Clutch Event",
                "category": "event",
                "cost": 5,
                "counter": 0,
                "copies": 2,
                "ablation_replacement": "",
                "ablation_delta_wr": None,
                "ablation_se": None,
                "ablation_z": None,
                "opening_games": 0,
                "opening_wr": None,
                "drawn_games": 50,
                "drawn_wr": 0.52,
                "played_games": 30,
                "played_wr": 0.6,
                "play_rate": 0.075,
            },
        ],
        "history": [
            {
                "stage": "stage1_ga",
                "gen": 0,
                "best_wr": 0.50,
                "best_se": 0.025,
                "mean_wr": 0.46,
                "unique_cards_in_pop": 28,
                "best_deck_id": "g0",
                "avg_copies": {"OP18-001": 3.0},
            },
            {
                "stage": "stage1_ga",
                "gen": 1,
                "best_wr": 0.54,
                "best_se": 0.022,
                "mean_wr": 0.49,
                "unique_cards_in_pop": 24,
                "best_deck_id": "g1",
                "avg_copies": {"OP18-001": 3.5},
            },
            {
                "stage": "stage3_ga",
                "gen": 0,
                "best_wr": 0.57,
                "best_se": 0.020,
                "mean_wr": 0.52,
                "unique_cards_in_pop": 20,
                "best_deck_id": "g2",
                "avg_copies": {"OP18-001": 4.0},
            },
        ],
    }


def test_single_dashboard_full_payload_and_offline_guarantees(tmp_path: Path):
    out_path = tmp_path / "reports" / "dashboard.html"
    deck_text = "1xOP18-060\n4xOP18-001\n4xOP18-002\n2xOP18-010\n"
    ret = generate_interactive_dashboard(_sample_summary_payload(), out_path, deck_text)
    assert ret == out_path

    html_text = out_path.read_text(encoding="utf-8")
    _assert_offline_and_valid_html(html_text, out_path)
    _assert_js_syntax_valid(html_text, tmp_path)

    assert "https://daavoo.github.io/open-optcg/#replay" in html_text
    assert "PROMOTED" in html_text
    assert "cycle1_lora.pt" in html_text
    assert "Copy Decklist" in html_text

    data = _extract_json_payload(html_text, "dashboard-data")
    assert data["deck_sim_text"] == deck_text
    assert len(data["deck_rows"]) == 3
    assert data["deck_rows"][0]["category"] == "character"
    assert data["deck_rows"][0]["delta"] == 2
    assert len(data["cut_rows"]) == 1
    assert data["cut_rows"][0]["card_id"] == "OP18-099"
    assert len(data["matchups"]) == 2
    assert len(data["history"]) == 3
    assert len(data["replays"]) == 2


def test_single_dashboard_xss_escaping(tmp_path: Path):
    payload = _sample_summary_payload()
    payload["leader_name"] = f"Luffy {XSS_SCRIPT} {XSS_BREAKOUT}"
    payload["preset"] = XSS_SCRIPT
    payload["champion_id"] = XSS_BREAKOUT
    payload["promoted_adapter"] = f"/tmp/{XSS_BREAKOUT}.pt"
    payload["attribution_rows"][0]["name"] = f"Card {XSS_SCRIPT} {XSS_BREAKOUT}"
    payload["attribution_rows"][0]["category"] = f"char {XSS_BREAKOUT}"
    payload["validation"]["champion"]["per_matchup"][0]["opponent_name"] = XSS_SCRIPT
    payload["validation"]["replays"][0]["opponent_name"] = XSS_BREAKOUT
    payload["validation"]["replays"][0]["filename"] = f"{XSS_SCRIPT}.jsonl"
    payload["human_diff"]["diff_rows"][0]["name"] = XSS_BREAKOUT
    payload["history"][1]["stage"] = f"stage_{XSS_BREAKOUT}"

    out_path = tmp_path / "xss_dashboard.html"
    deck_text = f"1xOP18-060 // {XSS_BREAKOUT}\n4xOP18-001\n"
    generate_interactive_dashboard(payload, out_path, deck_text)

    html_text = out_path.read_text(encoding="utf-8")
    _assert_offline_and_valid_html(html_text, out_path)
    _assert_js_syntax_valid(html_text, tmp_path)

    # Raw attack strings must never appear unescaped anywhere in the HTML document
    assert XSS_SCRIPT not in html_text
    assert XSS_BREAKOUT not in html_text
    assert "<img onerror=1>" not in html_text
    assert 'alert("xss")</script>' not in html_text

    # Embedded JSON still decodes cleanly to original strings
    data = _extract_json_payload(html_text, "dashboard-data")
    assert XSS_SCRIPT in data["leader_name"]
    assert XSS_BREAKOUT in data["leader_name"]
    assert XSS_BREAKOUT in data["deck_sim_text"]
    assert data["matchups"][0]["opponent_name"] == XSS_SCRIPT


def test_single_dashboard_edge_cases_empty_and_nonfinite(tmp_path: Path):
    payload: dict[str, Any] = {
        "leader": "OP99-001",
        "leader_name": "OP99-001",
        "preset": "quick",
        "champion_id": "deadbeef",
        "champion_cards": {"OP99-010": 4},
        "champion_profile": {"total": 4, "unique_cards": 1},
        "validation": {
            "champion": {
                "weighted_wr": 0.5,
                "weighted_se": 0.0,
                "ci95_low": 0.5,
                "ci95_high": 0.5,
                "total_games": 0,
                "total_truncated": 0,
                "per_matchup": [],
            },
            "human_baseline": None,
            "vs_human_paired": {
                "delta_wr": 0.1,
                "se": 0.0,
                "z_score": math.inf,
                "wins_champion_only": 1,
                "wins_human_only": 0,
            },
            "replays": [],
        },
        "human_diff": {
            "has_human_baseline": False,
            "diff_rows": [],
            "human_profile": None,
        },
        "ppo_cycles": [],
        "polish_log": [],
        "promoted_adapter": None,
        "attribution_rows": [
            {
                "card_id": "OP99-010",
                "name": "Solo",
                "category": "character",
                "cost": 2,
                "counter": 1000,
                "copies": 4,
                "ablation_delta_wr": math.nan,
                "ablation_z": -math.inf,
                "opening_wr": None,
                "drawn_wr": None,
                "played_wr": None,
                "play_rate": 0.0,
            }
        ],
        "history": [],
    }
    out_path = tmp_path / "edge_dashboard.html"
    generate_interactive_dashboard(payload, out_path, "1xOP99-001\n4xOP99-010\n")

    html_text = out_path.read_text(encoding="utf-8")
    _assert_offline_and_valid_html(html_text, out_path)
    _assert_js_syntax_valid(html_text, tmp_path)

    # Strict JSON (no raw NaN or Infinity tokens)
    data = _extract_json_payload(html_text, "dashboard-data")
    assert data["history"] == []
    assert data["replays"] == []
    assert data["human_wr"] is None
    assert data["attribution_rows"][0]["ablation_delta_wr"] is None
    assert data["attribution_rows"][0]["ablation_z"] == "-∞"
    assert data["deck_rows"][0]["delta"] is None


def test_multi_leader_dashboard_list_and_nested_h2h_and_minimal(tmp_path: Path):
    base_leaders = [
        {
            "leader": "OP18-060",
            "leader_name": "Leader Alpha",
            "champion_id": "c1",
            "champion_deck_text": "1xOP18-060\n4xOP18-001\n",
            "heldout_wr": 0.58,
            "heldout_se": 0.015,
            "ci95_low": 0.55,
            "ci95_high": 0.61,
            "vs_human_delta": 0.04,
            "objective": "minimax_blend",
            "dashboard_rel_path": "OP18-060/reports/dashboard.html",
            "format_name": "extra",
        },
        {
            "leader": "OP13-004",
            "leader_name": "Sabo",
            "champion_id": "c2",
            "champion_deck_text": "1xOP13-004\n4xOP13-010\n",
            "heldout_wr": 0.53,
        },
    ]

    # 1. List head_to_head format
    out_list = tmp_path / "multi_list.html"
    ret = generate_multi_leader_dashboard(
        {
            "format_name": "extra",
            "preset": "balanced",
            "objective": "minimax_blend",
            "dynamic_meta_rounds": 2,
            "leaders": base_leaders,
            "head_to_head": [
                {"row_leader": "OP18-060", "col_leader": "OP13-004", "wr": 0.57, "games": 200},
                {"row_leader": "OP13-004", "col_leader": "OP18-060", "wr": 0.43, "games": 200},
            ],
        },
        out_list,
    )
    assert ret == out_list
    html_list = out_list.read_text(encoding="utf-8")
    _assert_offline_and_valid_html(html_list, out_list)
    _assert_js_syntax_valid(html_list, tmp_path)
    data_list = _extract_json_payload(html_list, "multi-data")
    assert len(data_list["leaders"]) == 2
    assert data_list["head_to_head"]["cells"]["OP18-060"]["OP13-004"]["wr"] == 0.57
    assert data_list["head_to_head"]["cells"]["OP18-060"]["OP13-004"]["games"] == 200
    assert data_list["leaders"][0]["dashboard_rel_path"] == "OP18-060/reports/dashboard.html"
    assert data_list["leaders"][1]["dashboard_rel_path"] is None

    # 2. Nested dict head_to_head format
    out_dict = tmp_path / "multi_dict.html"
    generate_multi_leader_dashboard(
        {
            "leaders": base_leaders,
            "head_to_head": {
                "OP18-060": {"OP13-004": {"wr": 0.60, "games": 100}},
                "OP13-004": {"OP18-060": 0.40},
            },
        },
        out_dict,
    )
    html_dict = out_dict.read_text(encoding="utf-8")
    _assert_offline_and_valid_html(html_dict, out_dict)
    data_dict = _extract_json_payload(html_dict, "multi-data")
    assert data_dict["head_to_head"]["cells"]["OP18-060"]["OP13-004"]["wr"] == 0.60
    assert data_dict["head_to_head"]["cells"]["OP13-004"]["OP18-060"]["wr"] == 0.40

    # 3. Minimal empty summary
    out_empty = tmp_path / "multi_empty.html"
    generate_multi_leader_dashboard({}, out_empty)
    html_empty = out_empty.read_text(encoding="utf-8")
    _assert_offline_and_valid_html(html_empty, out_empty)
    data_empty = _extract_json_payload(html_empty, "multi-data")
    assert data_empty["leaders"] == []
    assert data_empty["head_to_head"]["leaders"] == []


def test_multi_leader_dashboard_xss_and_unsafe_href(tmp_path: Path):
    out_path = tmp_path / "multi_xss.html"
    generate_multi_leader_dashboard(
        {
            "title": f"Meta {XSS_SCRIPT} {XSS_BREAKOUT}",
            "format_name": XSS_BREAKOUT,
            "leaders": [
                {
                    "leader": "OP18-060",
                    "leader_name": f"{XSS_SCRIPT} {XSS_BREAKOUT}",
                    "champion_id": XSS_SCRIPT,
                    "champion_deck_text": f"1xOP18-060\n{XSS_BREAKOUT}\n",
                    "heldout_wr": 0.55,
                    "dashboard_rel_path": "javascript:alert(1)",
                },
                {
                    "leader": "OP13-004",
                    "leader_name": "EvilLink",
                    "heldout_wr": 0.50,
                    "dashboard_rel_path": "//evil.example/dash.html",
                },
            ],
            "head_to_head": [
                {
                    "row_leader": "OP18-060",
                    "col_leader": XSS_BREAKOUT,
                    "wr": 0.52,
                    "games": 100,
                }
            ],
        },
        out_path,
    )
    html_text = out_path.read_text(encoding="utf-8")
    _assert_offline_and_valid_html(html_text, out_path)
    _assert_js_syntax_valid(html_text, tmp_path)

    assert XSS_SCRIPT not in html_text
    assert XSS_BREAKOUT not in html_text
    assert "<img onerror=1>" not in html_text
    assert "javascript:alert(1)" not in html_text
    assert "//evil.example/dash.html" not in html_text

    data = _extract_json_payload(html_text, "multi-data")
    assert data["leaders"][0]["dashboard_rel_path"] is None
    assert data["leaders"][1]["dashboard_rel_path"] is None
    assert XSS_SCRIPT in data["leaders"][0]["leader_name"]


def test_single_dashboard_v2_sections_and_role_controls(tmp_path: Path):
    payload = _sample_summary_payload()
    payload["objective"] = "robust_core"
    payload["search_mode"] = "hybrid_bandit"
    payload["cvar_k"] = 3
    payload["consistency_penalty"] = 0.015
    payload["multi_variant_opponents"] = True
    payload["resumed_from"] = "/tmp/drive/prior_op18_run"
    payload["train_vs_blind"] = {
        "train_wr": 0.62,
        "blind_wr": 0.55,
        "gap": 0.07,
        "train_games": 128,
        "blind_games": 128,
        "seeds": 64,
        "overfit_warning": True,
    }
    payload["opponent_audit"] = {
        "specialist_count": 1,
        "total_opponents": 2,
        "all_specialists": False,
        "rows": [
            {
                "opponent_id": "OP13-004#0",
                "opponent_name": "Sabo (R/B)",
                "leader": "OP13-004",
                "weight": 0.6,
                "has_specialist": True,
                "champ_wr": 0.55,
                "human_wr": 0.52,
                "games": 64,
                "status": "ok",
            },
            {
                "opponent_id": "OP18-021#0",
                "opponent_name": "Franky (G/P)",
                "leader": "OP18-021",
                "weight": 0.4,
                "has_specialist": False,
                "champ_wr": 0.80,
                "human_wr": 0.79,
                "games": 64,
                "status": "no_specialist",
            },
        ],
    }
    payload["counter_adaptation"] = {
        "tested": 1,
        "rows": [
            {
                "opponent_id": "OP13-004#0",
                "opponent_name": "Sabo (R/B)",
                "leader": "OP13-004",
                "before_wr": 0.58,
                "after_wr": 0.51,
                "delta_wr": -0.07,
                "games": 32,
            }
        ],
    }
    payload["attribution_rows"][0]["role"] = "core"
    payload["attribution_rows"][0]["role_label_zh"] = "核心 Core"
    payload["attribution_rows"][0]["top_matchup"] = "Sabo (R/B)"
    payload["attribution_rows"][0]["top_matchup_delta"] = 0.08
    payload["attribution_rows"][1]["role"] = "tech"
    payload["attribution_rows"][1]["role_label_zh"] = "特定對局 Tech"
    payload["attribution_rows"][2]["role"] = "weak"
    payload["attribution_rows"][2]["role_label_zh"] = "待調整 Weak"

    out_path = tmp_path / "v2_dashboard.html"
    generate_interactive_dashboard(payload, out_path, "1xOP18-060\n4xOP18-001\n")
    html_text = out_path.read_text(encoding="utf-8")
    _assert_offline_and_valid_html(html_text, out_path)
    _assert_js_syntax_valid(html_text, tmp_path)

    # V2 metadata pills
    assert "hybrid_bandit" in html_text
    assert "robust_core" in html_text
    assert "cvar_k=3" in html_text
    assert "penalty=0.015" in html_text
    assert "multi-variant" in html_text
    assert "prior_op18_run" in html_text

    # Offline diagnostic sections rendered
    assert "Blind Generalization" in html_text
    assert "Overfit Warning" in html_text
    assert "Opponent Strength Audit" in html_text
    assert "Specialists: 1/2" in html_text
    assert "no_specialist" in html_text
    assert "Counter-Adaptation Stress Test" in html_text
    assert "-7.00%" in html_text

    # Card role filter pills and upgraded table headers
    assert 'id="attr-role-filters"' in html_text
    for role in ("all", "core", "flex", "tech", "weak"):
        assert f'data-role="{role}"' in html_text
    assert "Top Matchup" in html_text

    # Embedded JSON contains v2 payloads and card role fields
    data = _extract_json_payload(html_text, "dashboard-data")
    assert data["train_vs_blind"]["overfit_warning"] is True
    assert data["opponent_audit"]["specialist_count"] == 1
    assert data["counter_adaptation"]["tested"] == 1
    assert data["attribution_rows"][0]["role_label_zh"] == "核心 Core"
    assert data["attribution_rows"][0]["top_matchup"] == "Sabo (R/B)"

