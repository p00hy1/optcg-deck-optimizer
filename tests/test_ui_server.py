"""Integration tests for the zero-dependency OPTCG Deck Studio Web UI server."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from optcg_opt.legality import CardCatalog
from optcg_opt.ui_server import create_ui_server

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / ".cache" / "artifacts"
UI_APP_JS = REPO_ROOT / "src" / "optcg_opt" / "ui_assets" / "app.js"


def _http_get(url: str) -> tuple[int, str, dict[str, str]]:
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8"), dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8"), dict(exc.headers.items())


def _http_post(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


@pytest.fixture
def ui_url(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    # Seed a mock completed run
    sample_run = runs_dir / "demo_op18_060"
    (sample_run / "reports" / "replays").mkdir(parents=True)
    (sample_run / "reports" / "summary.json").write_text(
        json.dumps(
            {
                "leader": "OP18-060",
                "leader_name": "Saint Gunko",
                "preset": "quick",
                "champion_id": "OP18-060-demo",
                "champion_cards": {"OP18-093": 5},
                "champion_profile": {"curve": {"9": 5}},
                "validation": {
                    "champion": {"weighted_wr": 0.58, "weighted_se": 0.03, "total_games": 40, "per_matchup": []},
                    "replays": [],
                },
                "attribution_rows": [],
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    (sample_run / "reports" / "champion_deck.txt").write_text("1xOP18-060\n5xOP18-093\n", encoding="utf-8")
    (sample_run / "reports" / "dashboard.html").write_text("<!DOCTYPE html><html><body>ok</body></html>", encoding="utf-8")
    (sample_run / "reports" / "replays" / "match_1.jsonl").write_text('{"kind":"header","version":2}\n', encoding="utf-8")

    def _mock_cmd(_payload: dict) -> list[str]:
        return [
            sys.executable,
            "-u",
            "-c",
            "import time; print('mock-start', flush=True); time.sleep(30)",
        ]

    server = create_ui_server(ARTIFACTS, runs_dir, host="127.0.0.1", port=0, run_cmd_factory=_mock_cmd)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        yield f"http://127.0.0.1:{port}", runs_dir
    finally:
        server.ui_context.run_manager.stop()  # type: ignore[attr-defined]
        server.shutdown()
        server.server_close()


def test_static_assets_zero_cdn_and_valid_js(ui_url):
    base, _ = ui_url
    code, html_body, _ = _http_get(f"{base}/")
    assert code == 200
    assert "<!DOCTYPE html>" in html_body
    assert "OPTCG Deck Studio" in html_body
    # Zero external CDN scripts or stylesheets
    assert not re.search(r'<script[^>]+src=["\']https?://', html_body, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html_body, re.IGNORECASE)

    code_css, css_body, _ = _http_get(f"{base}/assets/styles.css")
    assert code_css == 200 and "--accent" in css_body

    code_js, js_body, _ = _http_get(f"{base}/assets/app.js")
    assert code_js == 200 and "OPTCG Deck Studio" in js_body
    assert "innerHTML" not in js_body

    # Blocked arbitrary asset path
    code_bad, _, _ = _http_get(f"{base}/assets/../ui_server.py")
    assert code_bad in (400, 404)

    res = subprocess.run(["node", "--check", str(UI_APP_JS)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"JS syntax error: {res.stderr}"


def test_bootstrap_pool_and_deck_validation(ui_url):
    base, _ = ui_url
    code, raw, _ = _http_get(f"{base}/api/bootstrap")
    assert code == 200
    boot = json.loads(raw)
    leaders = {item["cardNumber"]: item for item in boot["leaders"]}
    assert "OP18-060" in leaders
    assert leaders["OP18-060"]["hasAdapter"] is True
    assert len(boot["meta"]["standard"]) >= 8
    assert len(boot["meta"]["extra"]) >= 8
    assert set(boot["presets"].keys()) >= {"quick", "standard", "deep"}

    code_p, raw_p, _ = _http_get(f"{base}/api/pool?leader=OP18-060&format=standard")
    assert code_p == 200
    pool = json.loads(raw_p)
    ids = {c["cardNumber"]: c for c in pool["cards"]}
    assert pool["count"] >= 700
    assert "OP18-064" in ids
    assert "OP18-093" in ids and ids["OP18-093"]["copyLimit"] == 50
    assert "OP18-119" in ids
    assert any(cid.startswith("EB05-") for cid in ids)
    assert any(cid.startswith("ST38-") for cid in ids)
    assert not any(cid.startswith("FIX-") for cid in ids)
    assert all("Purple" in c["colors"] or "Black" in c["colors"] for c in pool["cards"] if c["colors"])

    html_body = (REPO_ROOT / "src" / "optcg_opt" / "ui_assets" / "index.html").read_text(encoding="utf-8")
    assert 'id="pool-set"' in html_body
    assert 'id="pool-sort"' in html_body
    js_body = UI_APP_JS.read_text(encoding="utf-8")
    assert ".slice(0, 220)" not in js_body
    assert "createDocumentFragment" in js_body

    # Extra format with max_set_number=17 excludes OP18-*
    code_e, raw_e, _ = _http_get(f"{base}/api/pool?leader=OP18-060&format=extra&max_set_number=17")
    assert code_e == 200
    pool_e = json.loads(raw_e)
    assert not any(c["cardNumber"].startswith("OP18-") for c in pool_e["cards"])

    # Valid deck vs 49-card invalid deck
    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    valid_deck = cat.default_community_deck("OP18-060")
    assert valid_deck is not None
    v_code, v_res = _http_post(
        f"{base}/api/validate-deck",
        {"leader": "OP18-060", "format": "standard", "cards": valid_deck.cards},
    )
    assert v_code == 200 and v_res["valid"] is True and v_res["profile"]["total"] == 50

    short_cards = dict(valid_deck.cards)
    short_cards["OP18-093"] -= 1
    s_code, s_res = _http_post(
        f"{base}/api/validate-deck",
        {"leader": "OP18-060", "format": "standard", "cards": short_cards},
    )
    assert s_code == 200 and s_res["valid"] is False and any("50" in e for e in s_res["errors"])


def test_runs_list_summary_replay_and_traversal_guards(ui_url):
    base, _ = ui_url
    code, raw, _ = _http_get(f"{base}/api/runs/list")
    assert code == 200
    runs = json.loads(raw)["runs"]
    assert any(r["run_name"] == "demo_op18_060" for r in runs)

    c_sum, raw_sum, _ = _http_get(f"{base}/api/runs/demo_op18_060/summary")
    assert c_sum == 200
    sum_data = json.loads(raw_sum)
    assert sum_data["champion_deck_text"].startswith("1xOP18-060")
    assert sum_data["replay_files"] == ["match_1.jsonl"]

    c_dash, dash_body, _ = _http_get(f"{base}/api/runs/demo_op18_060/dashboard")
    assert c_dash == 200 and "<!DOCTYPE html>" in dash_body

    c_rep, rep_body, _ = _http_get(f"{base}/api/runs/demo_op18_060/replays/match_1.jsonl")
    assert c_rep == 200 and '"version":2' in rep_body

    # Path traversal & invalid run name guards
    for bad_path in (
        "/api/runs/..%2Fetc/summary",
        "/api/runs/bad$name/summary",
        "/api/runs/demo_op18_060/replays/..%2F..%2Fsummary.json",
        "/api/runs/demo_op18_060/replays/not_jsonl.txt",
    ):
        bad_code, _, _ = _http_get(f"{base}{bad_path}")
        assert bad_code in (400, 403, 404), f"Expected rejection for {bad_path}, got {bad_code}"


def test_run_start_stream_and_stop(ui_url):
    base, _ = ui_url
    code, started = _http_post(
        f"{base}/api/runs/start",
        {"run_name": "mock_live_test", "mode": "single", "leader": "OP18-060"},
    )
    assert code == 202 and started["status"] == "running"

    # Wait briefly for stdout line
    seen = False
    for _ in range(20):
        _, raw_st, _ = _http_get(f"{base}/api/runs/status")
        st = json.loads(raw_st)
        if any("mock-start" in ln for ln in st["logs"]):
            seen = True
            break
        time.sleep(0.1)
    assert seen, "Expected mock-start log line from running subprocess"

    # Reject concurrent second run
    dup_code, _ = _http_post(
        f"{base}/api/runs/start",
        {"run_name": "mock_live_test_2", "mode": "single", "leader": "OP18-060"},
    )
    assert dup_code == 409

    # Stop cleanly
    stop_code, stopped = _http_post(f"{base}/api/runs/stop", {})
    assert stop_code == 200 and stopped["status"] in ("stopped", "succeeded", "failed")


def test_colab_notebook_cell_3b_handles_sys_path_and_prereqs():
    nb_path = REPO_ROOT / "notebooks" / "OPTCG_Deck_Optimizer_Colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    cell2 = next(src for src in cells if src.startswith("#@title 2."))
    assert "sys.executable" in cell2
    assert "sys.path.insert" in cell2
    assert "importlib.invalidate_caches()" in cell2

    cell3b = next(src for src in cells if src.startswith("#@title 3B."))
    assert "_src_dir" in cell3b
    assert "legality-catalog.json" in cell3b
    idx_insert = cell3b.index("sys.path.insert(0, _src_dir)")
    idx_import = cell3b.index("from optcg_opt.ui_server import launch_colab_ui")
    assert idx_insert < idx_import


def test_live_status_leading_deck_and_replay_timeline_endpoints(ui_url):
    base, runs_dir = ui_url
    run_name = "demo_live_run"
    ckpt = runs_dir / run_name / "checkpoints"
    replays = ckpt / "live_replays"
    replays.mkdir(parents=True)

    sample_jsonl = (
        json.dumps(
            {
                "kind": "header",
                "version": 2,
                "config": {
                    "p1Deck": "OP18-060-demo",
                    "p2Deck": "OP09-042#0",
                    "p1CustomDeck": {
                        "id": "OP18-060-demo",
                        "leader": "OP18-060",
                        "cards": {"OP18-084": 4, "OP18-093": 5},
                    },
                    "seed": "live-1",
                },
                "scorer": {"seat": "p1", "won": True, "opponent": "OP09-042#0"},
            }
        )
        + "\n"
        + json.dumps(
            {
                "kind": "decision",
                "revision": 0,
                "turn": 1,
                "player": "p1",
                "actionId": "r0:play:1:p1-card-1",
            }
        )
        + "\n"
    )
    (replays / "s1_g1_sample.jsonl").write_text(sample_jsonl, encoding="utf-8")
    (ckpt / "live_status.json").write_text(
        json.dumps(
            {
                "leader": "OP18-060",
                "total_games_done": 120,
                "finished": False,
                "stage_id": "stage1_ga",
                "stage_label": "Stage 1 演化",
                "stage_games_done": 80,
                "stage_games_total": 160,
                "stage_pct": 50.0,
                "games_per_sec": 20.0,
                "stage_eta_s": 4.0,
                "detail": "gen 1/2",
                "leading_deck": {
                    "deck_id": "OP18-060-demo",
                    "leader": "OP18-060",
                    "stage": "stage1_ga",
                    "gen": 1,
                    "weighted_wr": 0.6,
                    "weighted_se": 0.04,
                    "cards": {"OP18-084": 4, "OP18-093": 5},
                    "per_matchup": [],
                },
                "live_replays": [
                    {
                        "filename": "s1_g1_sample.jsonl",
                        "stage": "s1_g1",
                        "label": "Stage 1 世代 1",
                        "opponent_id": "OP09-042#0",
                        "opponent_name": "Buggy (U)",
                        "cand_seat": "p1",
                        "won": True,
                        "turns": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    code_s, _ = _http_post(
        f"{base}/api/runs/start",
        {"run_name": run_name, "mode": "single", "leader": "OP18-060"},
    )
    assert code_s == 202
    try:
        c_st, raw_st, _ = _http_get(f"{base}/api/runs/status")
        assert c_st == 200
        st = json.loads(raw_st)
        live = st["live"]
        assert live["stage_pct"] == 50.0
        assert live["run_name"] == run_name
        card_rows = live["leading_deck"]["card_rows"]
        assert any(r["card_id"] == "OP18-093" and r["qty"] == 5 for r in card_rows)
        assert any(sg["id"] == "stage1_ga" and sg["active"] is True for sg in st["stages"])

        c_dl, dl_body, _ = _http_get(f"{base}/api/runs/{run_name}/live-replays/s1_g1_sample.jsonl")
        assert c_dl == 200 and "p1-card-1" in dl_body

        c_tl, raw_tl, _ = _http_get(
            f"{base}/api/runs/{run_name}/replay-timeline?scope=live&file=s1_g1_sample.jsonl"
        )
        assert c_tl == 200
        tl = json.loads(raw_tl)
        assert "Saint Gunko" in tl["meta"]["p1_leader"]
        assert "OP18-084" in tl["turns"][0]["actions"][0]["text"]

        c_fin, raw_fin, _ = _http_get(
            f"{base}/api/runs/demo_op18_060/replay-timeline?scope=final&file=match_1.jsonl"
        )
        assert c_fin == 200 and "meta" in json.loads(raw_fin)

        # Traversal & invalid scope guards
        for bad_url in (
            f"{base}/api/runs/{run_name}/live-replays/..%2F..%2Flive_status.json",
            f"{base}/api/runs/{run_name}/replay-timeline?scope=bogus&file=s1_g1_sample.jsonl",
            f"{base}/api/runs/{run_name}/replay-timeline?scope=live&file=..%2Fsecret.jsonl",
            f"{base}/api/runs/{run_name}/live-replays/s1_g1_sample.jsonl?leader=..%2Fbad",
        ):
            bad_code, _, _ = _http_get(bad_url)
            assert bad_code in (400, 403, 404), f"Expected rejection for {bad_url}, got {bad_code}"
    finally:
        _http_post(f"{base}/api/runs/stop", {})


def test_multicycle_active_pill_reuse_addr_polling_retry_and_cell3b_reload(ui_url):
    base, runs_dir = ui_url
    run_name = "cycle2_active_run"
    ckpt = runs_dir / run_name / "checkpoints"
    ckpt.mkdir(parents=True)
    # Cycle 0 PPO already finished, but Cycle 2 PPO is actively running
    (ckpt / "stage2_ppo_c0.json").write_text("{}", encoding="utf-8")
    (ckpt / "polish.json").write_text("{}", encoding="utf-8")
    (ckpt / "live_status.json").write_text(
        json.dumps(
            {
                "leader": "OP18-060",
                "stage_id": "stage2_ppo",
                "stage_label": "Stage 2 PPO LoRA (輪次 2/2)",
                "stage_games_done": 12,
                "stage_games_total": None,
                "stage_pct": 42.0,
                "games_per_sec": 1.2,
                "stage_eta_s": 60.0,
                "total_games_done": 500,
                "detail": "iter 4/28",
                "leading_deck": None,
                "live_replays": [],
                "finished": False,
            }
        ),
        encoding="utf-8",
    )

    server = create_ui_server(ARTIFACTS, runs_dir, host="127.0.0.1", port=0)
    try:
        assert server.allow_reuse_address is True
    finally:
        server.server_close()

    code_s, _ = _http_post(
        f"{base}/api/runs/start",
        {"run_name": run_name, "mode": "single", "leader": "OP18-060"},
    )
    assert code_s == 202
    try:
        _, raw_st, _ = _http_get(f"{base}/api/runs/status")
        st = json.loads(raw_st)
        ppo_stage = next(sg for sg in st["stages"] if sg["id"] == "stage2_ppo")
        assert ppo_stage["active"] is True
        assert ppo_stage["done"] is False
    finally:
        _http_post(f"{base}/api/runs/stop", {})

    js_body = UI_APP_JS.read_text(encoding="utf-8")
    assert "pollFailCount" in js_body
    assert "pollInFlight" in js_body
    assert "連線暫時中斷，自動重試中" in js_body
    assert "innerHTML" not in js_body

    nb_path = REPO_ROOT / "notebooks" / "OPTCG_Deck_Optimizer_Colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    cell3b = next(src for src in cells if src.startswith("#@title 3B."))
    assert "sys.modules.pop" in cell3b
    assert "_ACTIVE_COLAB_SERVER" in cell3b
    assert cell3b.index("sys.modules.pop") < cell3b.index("from optcg_opt.ui_server import launch_colab_ui")


def test_auto_run_name_generation_and_defaults(ui_url):
    base, _ = ui_url
    code1, st1 = _http_post(
        f"{base}/api/runs/start",
        {"run_name": "", "mode": "single", "leader": "OP18-060", "preset": "deep"},
    )
    assert code1 == 202
    name1 = st1["run_name"]
    assert re.match(r"^op18_060_deep_\d{8}_\d{6}(_\d+)?$", name1), name1
    _http_post(f"{base}/api/runs/stop", {})

    code2, st2 = _http_post(
        f"{base}/api/runs/start",
        {"run_name": "auto", "mode": "single", "leader": "OP18-060", "preset": "deep"},
    )
    assert code2 == 202
    name2 = st2["run_name"]
    assert re.match(r"^op18_060_deep_\d{8}_\d{6}(_\d+)?$", name2), name2
    assert name2 != name1
    _http_post(f"{base}/api/runs/stop", {})

    html_body = (REPO_ROOT / "src" / "optcg_opt" / "ui_assets" / "index.html").read_text(encoding="utf-8")
    assert 'id="input-run-name" value=""' in html_body

    nb = json.loads((REPO_ROOT / "notebooks" / "OPTCG_Deck_Optimizer_Colab.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    cell4 = next(src for src in cells if src.startswith("#@title 4."))
    assert 'RUN_NAME = ""' in cell4
    assert "time.strftime('%Y%m%d_%H%M%S')" in cell4

    cell5 = next(src for src in cells if src.startswith("#@title 5."))
    assert "subprocess.Popen" in cell5
    assert '"-u"' in cell5
    assert "PYTHONPATH" in cell5
    assert "flush=True" in cell5


def test_v2_bootstrap_variants_and_parse_deck(ui_url):
    base, _ = ui_url
    code_b, raw_b, _ = _http_get(f"{base}/api/bootstrap")
    assert code_b == 200
    boot = json.loads(raw_b)
    assert "upstream" in boot
    assert set(boot["upstream"].keys()) >= {"current_sha", "current_model_release"}
    assert all("hasSpecialist" in opp for opp in boot["meta"]["standard"])
    assert all("hasSpecialist" in opp for opp in boot["meta"]["extra"])

    code_v, raw_v, _ = _http_get(f"{base}/api/opponents/variants?leader=OP09-042&format=standard")
    assert code_v == 200
    vdata = json.loads(raw_v)
    assert vdata["leader"] == "OP09-042"
    assert len(vdata["train_variants"]) == 4
    assert len(vdata["blind_variants"]) == 3
    assert vdata["has_specialist"] is True

    code_bad_l, _, _ = _http_get(f"{base}/api/opponents/variants?leader=..%2Fbad")
    assert code_bad_l == 400

    cat = CardCatalog.from_json(ARTIFACTS / "legality-catalog.json")
    valid_deck = cat.default_community_deck("OP18-060")
    assert valid_deck is not None
    code_ok, parsed = _http_post(
        f"{base}/api/opponents/parse-deck",
        {"text": valid_deck.to_sim_text(), "format": "standard"},
    )
    assert code_ok == 200
    assert parsed["valid"] is True
    assert parsed["leader"] == "OP18-060"
    assert parsed["total_cards"] == 50
    assert parsed["has_specialist"] is True
    assert parsed["cards"] == valid_deck.cards

    code_bad, bad_res = _http_post(
        f"{base}/api/opponents/parse-deck",
        {"text": "not a valid deck line!!!", "format": "standard"},
    )
    assert code_bad == 400
    assert "error" in bad_res

    code_empty, _ = _http_post(f"{base}/api/opponents/parse-deck", {"text": "   "})
    assert code_empty == 400


def test_v2_runs_compare_and_fallback_and_traversal_guards(ui_url):
    base, runs_dir = ui_url
    run_b = runs_dir / "demo_op18_060_v2"
    (run_b / "checkpoints").mkdir(parents=True)
    (run_b / "checkpoints" / "final_summary.json").write_text(
        json.dumps(
            {
                "leader": "OP18-060",
                "leader_name": "Saint Gunko",
                "champion_cards": {"OP18-093": 4, "OP18-084": 1},
                "validation": {
                    "champion": {
                        "weighted_wr": 0.64,
                        "weighted_se": 0.02,
                        "total_games": 80,
                        "per_matchup": [
                            {"opponent_id": "OP09-042#0", "opponent_name": "Buggy", "win_rate": 0.62}
                        ],
                    },
                    "blind_generalization": {"weighted_wr": 0.60},
                },
            }
        ),
        encoding="utf-8",
    )

    code_c, raw_c, _ = _http_get(f"{base}/api/runs/compare?run_a=demo_op18_060&run_b=demo_op18_060_v2")
    assert code_c == 200
    cmp_data = json.loads(raw_c)
    assert cmp_data["run_a"] == "demo_op18_060"
    assert cmp_data["run_b"] == "demo_op18_060_v2"
    assert cmp_data["heldout_wr_a"] == pytest.approx(0.58)
    assert cmp_data["heldout_wr_b"] == pytest.approx(0.64)
    assert cmp_data["heldout_wr_delta"] == pytest.approx(0.06)
    assert any(x["card_id"] == "OP18-084" and x["delta"] == 1 for x in cmp_data["added"])
    assert any(x["card_id"] == "OP18-093" and x["delta"] == -1 for x in cmp_data["changed"])
    assert any(m["opponent_id"] == "OP09-042#0" and m["wr_b"] == pytest.approx(0.62) for m in cmp_data["matchup_deltas"])

    code_miss, _, _ = _http_get(f"{base}/api/runs/compare?run_a=demo_op18_060&run_b=nonexistent_run")
    assert code_miss == 404

    for bad_q in (
        "run_a=..%2Fetc&run_b=demo_op18_060",
        "run_a=demo_op18_060&run_b=bad$name",
    ):
        code_bad, _, _ = _http_get(f"{base}/api/runs/compare?{bad_q}")
        assert code_bad == 400


def test_v2_upstream_status_and_sync_endpoints(ui_url, monkeypatch):
    base, _ = ui_url
    mock_status = {
        "ok": True,
        "current_sha": "1111111",
        "latest_sha": "2222222",
        "commits_behind": 3,
        "current_model_release": "model-v74-ppo",
        "latest_model_release": "model-v75-ppo",
        "has_engine_update": True,
        "has_model_update": True,
        "latest_commit_message": "Add OP19 support",
        "latest_commit_date": "2026-12-30T00:00:00Z",
        "checked_at": 1700000000.0,
    }
    monkeypatch.setattr("optcg_opt.ui_server.check_upstream_status", lambda _dir: mock_status)

    code_u, raw_u, _ = _http_get(f"{base}/api/upstream/status")
    assert code_u == 200
    assert json.loads(raw_u) == mock_status

    gate = threading.Event()

    def _fake_sync(_art, _repo, *, target_sha=None, target_model_release=None):
        gate.wait(timeout=2.0)
        return {
            "ok": True,
            "stage": "complete",
            "rolled_back": False,
            "target_sha": target_sha,
            "target_model_release": target_model_release,
        }

    monkeypatch.setattr("optcg_opt.ui_server.safe_sync_upstream", _fake_sync)

    code_s1, st1 = _http_post(
        f"{base}/api/upstream/sync",
        {"target_sha": "2222222", "target_model_release": "model-v75-ppo"},
    )
    assert code_s1 == 202 and st1["status"] == "running"

    code_dup, _ = _http_post(f"{base}/api/upstream/sync", {})
    assert code_dup == 409

    gate.set()
    final_st = None
    for _ in range(30):
        _, raw_ss, _ = _http_get(f"{base}/api/upstream/sync-status")
        ss = json.loads(raw_ss)
        if ss["status"] in ("succeeded", "failed"):
            final_st = ss
            break
        time.sleep(0.05)
    assert final_st is not None and final_st["status"] == "succeeded"
    assert final_st["result"]["target_model_release"] == "model-v75-ppo"


def test_v2_run_manager_build_command_flags_and_resume_validation(tmp_path: Path):
    import yaml

    from optcg_opt.ui_server import RunManager

    runs_dir = tmp_path / "runs"
    prev_run = runs_dir / "prev_op18_run"
    prev_run.mkdir(parents=True)
    work_dir = runs_dir / "next_op18_run"
    rm = RunManager(ARTIFACTS, runs_dir)

    cmd, mode = rm._build_command(
        {
            "mode": "single",
            "leader": "OP18-060",
            "multi_variant_opponents": False,
            "use_compile": True,
            "rerun_screening": True,
            "counter_adapt_top_k": 3,
            "resume_from_run": "prev_op18_run",
            "constraints": {
                "max_unique_cards": 15,
                "min_copies_per_card": 2,
            },
            "custom_meta_opponents": [
                {
                    "id": "custom-op09-042",
                    "name": "Custom Buggy",
                    "leader": "OP09-042",
                    "weight": 0.25,
                    "cards": {"OP09-043": 4},
                    "variant_decks": [{"OP09-043": 4}],
                    "variant_labels": ["v1"],
                    "blind_variant_decks": [{"OP09-043": 3}],
                    "blind_variant_labels": ["b1"],
                }
            ],
        },
        work_dir,
    )
    assert mode == "single"
    assert cmd[cmd.index("--objective") + 1] == "robust_core"
    assert cmd[cmd.index("--cvar-k") + 1] == "3"
    assert cmd[cmd.index("--consistency-penalty") + 1] == "0.015"
    assert cmd[cmd.index("--max-unique-cards") + 1] == "15"
    assert cmd[cmd.index("--min-copies-per-card") + 1] == "2"
    assert "--no-multi-variant" in cmd
    assert "--use-compile" in cmd
    assert "--rerun-screening" in cmd
    assert cmd[cmd.index("--counter-adapt-top-k") + 1] == "3"
    assert cmd[cmd.index("--resume-from") + 1] == str(prev_run.resolve())

    meta_yaml = yaml.safe_load((work_dir / "ui_custom_meta.yaml").read_text(encoding="utf-8"))
    opp = meta_yaml["opponents"][0]
    assert opp["cards"] == {"OP09-043": 4}
    assert opp["variant_decks"] == [{"OP09-043": 4}]
    assert opp["variant_labels"] == ["v1"]
    assert opp["blind_variant_decks"] == [{"OP09-043": 3}]
    assert opp["blind_variant_labels"] == ["b1"]

    with pytest.raises(ValueError):
        rm._build_command(
            {"mode": "single", "leader": "OP18-060", "resume_from_run": "../etc"},
            work_dir,
        )
    with pytest.raises(ValueError):
        rm._build_command(
            {"mode": "single", "leader": "OP18-060", "resume_from_run": "does_not_exist"},
            work_dir,
        )

    html_body = (REPO_ROOT / "src" / "optcg_opt" / "ui_assets" / "index.html").read_text(encoding="utf-8")
    for elem_id in (
        "btn-upstream-check",
        "upstream-badge",
        "upstream-panel",
        "deepen-banner",
        "chk-rerun-screening",
        "input-max-unique",
        "chk-ban-one-ofs",
        "chk-multi-variant",
        "chk-use-compile",
        "chk-counter-adapt",
        "btn-deepen-run",
        "select-compare-run",
        "btn-compare-runs",
        "results-compare-card",
        "res-opp-audit-card",
        "res-attr-role-filters",
    ):
        assert f'id="{elem_id}"' in html_body, f"Missing element #{elem_id}"


def test_track5_upstream_sync_validation_csrf_and_content_length(ui_url):
    import http.client
    from urllib.parse import urlparse

    base, _ = ui_url
    parsed = urlparse(base)

    # Option-injection SHA and traversal model release rejected with 400
    c_sha, b_sha = _http_post(f"{base}/api/upstream/sync", {"target_sha": "--upload-pack=evil"})
    assert c_sha == 400 and "error" in b_sha

    c_rel, b_rel = _http_post(f"{base}/api/upstream/sync", {"target_model_release": "../../etc"})
    assert c_rel == 400 and "error" in b_rel

    # Non-JSON Content-Type on non-empty POST rejected with 415
    req = urllib.request.Request(
        f"{base}/api/validate-deck",
        data=b"{}",
        headers={"Content-Type": "text/plain"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=10)
    assert exc_info.value.code == 415

    # Non-integer / negative Content-Length -> 400, oversized Content-Length -> 413
    for hdr_val, expected in (("abc", 400), ("-5", 400), (str(2 * 1024 * 1024 + 1), 413)):
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10)
        try:
            conn.putrequest("POST", "/api/validate-deck")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", hdr_val)
            conn.endheaders()
            resp = conn.getresponse()
            resp.read()
            assert resp.status == expected, f"Content-Length={hdr_val} expected {expected}, got {resp.status}"
        finally:
            conn.close()


def test_track5_symlink_escapes_and_multi_leader_dashboard_route(ui_url, tmp_path: Path):
    base, runs_dir = ui_url
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")

    # Symlink escapes inside an existing run directory
    sym_run = runs_dir / "sym_escape_run"
    (sym_run / "reports" / "replays").mkdir(parents=True)
    (sym_run / "reports" / "dashboard.html").symlink_to(secret)
    (sym_run / "reports" / "summary.json").symlink_to(secret)
    (sym_run / "reports" / "replays" / "leak.jsonl").symlink_to(secret)

    c_dash, dash_body, _ = _http_get(f"{base}/api/runs/sym_escape_run/dashboard")
    assert c_dash in (400, 404) and "TOP_SECRET" not in dash_body

    c_sum, sum_body, _ = _http_get(f"{base}/api/runs/sym_escape_run/summary")
    assert c_sum in (400, 404) and "TOP_SECRET" not in sum_body

    c_rep, rep_body, _ = _http_get(f"{base}/api/runs/sym_escape_run/replays/leak.jsonl")
    assert c_rep in (400, 404) and "TOP_SECRET" not in rep_body

    # Symlinked run directory itself must be skipped from listing
    sym_dir = runs_dir / "sym_dir_run"
    sym_dir.symlink_to(runs_dir / "demo_op18_060")
    _, raw_list, _ = _http_get(f"{base}/api/runs/list")
    run_names = [r["run_name"] for r in json.loads(raw_list)["runs"]]
    assert "sym_dir_run" not in run_names

    # Multi-leader sub-dashboard route
    multi_run = runs_dir / "demo_multi_run"
    sub_dash = multi_run / "leaders" / "OP18-060" / "reports" / "dashboard.html"
    sub_dash.parent.mkdir(parents=True)
    sub_dash.write_text("<!DOCTYPE html><html><body>leader-op18-060</body></html>", encoding="utf-8")
    (multi_run / "multi_leader_config.json").write_text(
        json.dumps({"leaders": ["OP18-060"], "format_name": "standard"}),
        encoding="utf-8",
    )

    c_ld, ld_body, _ = _http_get(f"{base}/api/runs/demo_multi_run/leaders/OP18-060/reports/dashboard.html")
    assert c_ld == 200 and "leader-op18-060" in ld_body

    for bad_path in (
        "/api/runs/demo_multi_run/leaders/..%2F..%2Fetc/reports/dashboard.html",
        "/api/runs/demo_multi_run/leaders/--bad/reports/dashboard.html",
        "/api/runs/..%2Fetc/leaders/OP18-060/reports/dashboard.html",
    ):
        c_bad, _, _ = _http_get(f"{base}{bad_path}")
        assert c_bad == 400, f"Expected 400 for {bad_path}, got {c_bad}"

    # list_runs_payload includes multi_leader_config.json-only runs
    _, raw_list2, _ = _http_get(f"{base}/api/runs/list")
    runs_after = json.loads(raw_list2)["runs"]
    multi_entry = next((r for r in runs_after if r["run_name"] == "demo_multi_run"), None)
    assert multi_entry is not None and multi_entry["mode"] == "multi"


def test_track5_run_start_validation_and_mutual_exclusion(tmp_path: Path, monkeypatch):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)
    prior = runs_dir / "prior_op09"
    prior.mkdir()
    (prior / "run_config.json").write_text(json.dumps({"leader": "OP09-042"}), encoding="utf-8")

    server = create_ui_server(
        ARTIFACTS,
        runs_dir,
        host="127.0.0.1",
        port=0,
        run_cmd_factory=lambda _p: [sys.executable, "-u", "-c", "import time; time.sleep(10)"],
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        bad_payloads = [
            {"run_name": "bad_constraints", "mode": "single", "leader": "OP18-060", "constraints": ["not-dict"]},
            {"run_name": "bad_nan", "mode": "single", "leader": "OP18-060", "minimax_alpha": "nan"},
            {"run_name": "bad_inf", "mode": "single", "leader": "OP18-060", "mirror_weight": "inf"},
            {"run_name": "bad_flag_leader", "mode": "single", "leader": "--foo"},
            {"run_name": "bad_flag_set", "mode": "single", "leader": "OP18-060", "constraints": {"allowed_sets": ["--evil"]}},
            {"run_name": "bad_flag_card", "mode": "single", "leader": "OP18-060", "constraints": {"banned_cards": ["--evil"]}},
            {"run_name": "bad_device", "mode": "single", "leader": "OP18-060", "device": "cpu;rm"},
            {"run_name": "cross_leader", "mode": "single", "leader": "OP18-060", "resume_from_run": "prior_op09"},
            {"run_name": "multi_resume", "mode": "multi", "leaders": ["OP18-060"], "resume_from_run": "prior_op09"},
            {"run_name": "prior_op09", "mode": "single", "leader": "OP09-042", "resume_from_run": "prior_op09"},
        ]
        for payload in bad_payloads:
            code, res = _http_post(f"{base}/api/runs/start", payload)
            assert code == 400 and "error" in res, f"Expected 400 for {payload}, got {code}: {res}"
            if payload["run_name"] != "prior_op09":
                assert not (runs_dir / payload["run_name"]).exists()

        # Upstream sync running -> POST /api/runs/start returns 409
        gate = threading.Event()

        def _slow_sync(_art, _repo, *, target_sha=None, target_model_release=None):
            gate.wait(timeout=3.0)
            return {"ok": True, "stage": "complete", "rolled_back": False}

        monkeypatch.setattr("optcg_opt.ui_server.safe_sync_upstream", _slow_sync)
        c_sync, _ = _http_post(f"{base}/api/upstream/sync", {})
        assert c_sync == 202
        c_run_blocked, _ = _http_post(
            f"{base}/api/runs/start",
            {"run_name": "blocked_by_sync", "mode": "single", "leader": "OP18-060"},
        )
        assert c_run_blocked == 409
        gate.set()
        for _ in range(40):
            _, raw_ss, _ = _http_get(f"{base}/api/upstream/sync-status")
            if json.loads(raw_ss)["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.05)

        # Optimization run active -> POST /api/upstream/sync returns 409
        c_run, _ = _http_post(
            f"{base}/api/runs/start",
            {"run_name": "active_blocks_sync", "mode": "single", "leader": "OP18-060"},
        )
        assert c_run == 202
        try:
            c_sync_blocked, _ = _http_post(f"{base}/api/upstream/sync", {})
            assert c_sync_blocked == 409
        finally:
            _http_post(f"{base}/api/runs/stop", {})
    finally:
        server.ui_context.run_manager.stop()  # type: ignore[attr-defined]
        server.shutdown()
        server.server_close()


def test_track5_nonfinite_summary_and_unicode_max_set_and_reload_artifacts(ui_url, tmp_path: Path):
    import shutil

    from optcg_opt.ui_server import RunManager, UIContext

    base, runs_dir = ui_url

    # Literal Infinity in summary.json z_score must serialize cleanly to null (no 500)
    inf_run = runs_dir / "inf_summary_run"
    (inf_run / "reports").mkdir(parents=True)
    (inf_run / "reports" / "summary.json").write_text(
        '{"leader":"OP18-060","validation":{"vs_human_paired":{"delta_wr":0.2,"z_score":Infinity,"n_pairs":10}}}',
        encoding="utf-8",
    )
    c_inf, raw_inf, _ = _http_get(f"{base}/api/runs/inf_summary_run/summary")
    assert c_inf == 200
    parsed_inf = json.loads(raw_inf)
    assert parsed_inf["summary"]["validation"]["vs_human_paired"]["z_score"] is None

    # Unicode superscript digit in max_set_number must never 500
    c_sup, _, _ = _http_get(f"{base}/api/pool?leader=OP18-060&max_set_number=%C2%B2")
    assert c_sup in (200, 400)

    # Validate format check on validate-deck
    c_fmt, _ = _http_post(f"{base}/api/validate-deck", {"leader": "OP18-060", "format": "bogus", "cards": {}})
    assert c_fmt == 400

    # UIContext.reload_artifacts() refreshes model_release & models_dir from manifest.json
    art_dir = tmp_path / "artifacts"
    (art_dir / "models" / "model-v74-ppo").mkdir(parents=True)
    (art_dir / "models" / "model-v75-ppo").mkdir(parents=True)
    shutil.copy2(ARTIFACTS / "legality-catalog.json", art_dir / "legality-catalog.json")
    (art_dir / "models" / "model-v74-ppo" / "scorer-model.json").write_text("{}", encoding="utf-8")
    (art_dir / "models" / "model-v75-ppo" / "scorer-model.json").write_text("{}", encoding="utf-8")
    (art_dir / "manifest.json").write_text(json.dumps({"modelRelease": "model-v74-ppo"}), encoding="utf-8")

    ctx = UIContext(art_dir, tmp_path / "ctx_runs")
    assert ctx.model_release == "model-v74-ppo"
    assert ctx.models_dir == art_dir.resolve() / "models" / "model-v74-ppo"

    (art_dir / "manifest.json").write_text(json.dumps({"modelRelease": "model-v75-ppo"}), encoding="utf-8")
    ctx.reload_artifacts()
    assert ctx.model_release == "model-v75-ppo"
    assert ctx.models_dir == art_dir.resolve() / "models" / "model-v75-ppo"

    # RunManager._inspect_checkpoints numeric cycle sort & multi_rounds done check
    rm = RunManager(ARTIFACTS, runs_dir)
    ckpt_sort = runs_dir / "cycle_sort_run" / "checkpoints"
    ckpt_sort.mkdir(parents=True)
    (ckpt_sort / "stage3_ga_c2.json").write_text(
        json.dumps({"best_deck": {"leader": "OP18-060", "cards": {"OP18-093": 1}}, "history": [{"gen": 2}]}),
        encoding="utf-8",
    )
    (ckpt_sort / "stage3_ga_c10.json").write_text(
        json.dumps({"best_deck": {"leader": "OP18-060", "cards": {"OP18-093": 10}}, "history": [{"gen": 10}]}),
        encoding="utf-8",
    )
    _, hist, live = rm._inspect_checkpoints(str(runs_dir / "cycle_sort_run"))
    assert [h["gen"] for h in hist] == [2, 10]
    assert live is not None and live["leading_deck"]["cards"] == {"OP18-093": 10}

    multi_prog = runs_dir / "multi_prog_run"
    multi_prog.mkdir()
    (multi_prog / "multi_state.json").write_text(
        json.dumps({"completed_rounds": 1, "total_rounds": 3}),
        encoding="utf-8",
    )
    stages_multi, _, _ = rm._inspect_checkpoints(str(multi_prog))
    r_stage = next(sg for sg in stages_multi if sg["id"] == "multi_rounds")
    assert r_stage["done"] is False and r_stage["active"] is True
    assert "(1/3)" in r_stage["label"]


def test_launch_colab_ui_port_fallback_and_sys_tracking(tmp_path: Path):
    import sys as _sys

    import optcg_opt.ui_server as ui_mod
    from optcg_opt.ui_server import create_ui_server, launch_colab_ui

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)

    blocker = create_ui_server(ARTIFACTS, runs_dir, host="127.0.0.1", port=0)
    blocker_port = int(blocker.server_address[1])
    blocker_thread = threading.Thread(target=blocker.serve_forever, daemon=True)
    blocker_thread.start()

    srv1 = None
    srv2 = None
    try:
        # 1. Requested port is busy -> falls back to next free port and serves API.
        srv1 = launch_colab_ui(ARTIFACTS, runs_dir, port=blocker_port)
        fallback_port = int(srv1.server_address[1])
        assert fallback_port != blocker_port
        code, raw, _ = _http_get(f"http://127.0.0.1:{fallback_port}/api/bootstrap")
        assert code == 200
        assert json.loads(raw)["leaders"]

        # 2. Simulate sys.modules.pop wiping module global while sys._optcg_active_colab_server remains.
        ui_mod._ACTIVE_COLAB_SERVER = None
        assert getattr(_sys, "_optcg_active_colab_server", None) is srv1

        srv2 = launch_colab_ui(ARTIFACTS, runs_dir, port=fallback_port)
        assert int(srv2.server_address[1]) == fallback_port
        assert srv2 is not srv1
        code2, _, _ = _http_get(f"http://127.0.0.1:{fallback_port}/api/bootstrap")
        assert code2 == 200
    finally:
        for s in (srv2, srv1, blocker):
            if s is None:
                continue
            try:
                s.shutdown()
            except OSError:
                pass
            try:
                s.server_close()
            except OSError:
                pass
        ui_mod._ACTIVE_COLAB_SERVER = None
        _sys._optcg_active_colab_server = None  # type: ignore[attr-defined]


def test_colab_cell_3b_defensive_shutdown_guards():
    nb = json.loads(
        (Path(__file__).resolve().parents[1] / "notebooks" / "OPTCG_Deck_Optimizer_Colab.ipynb").read_text(
            encoding="utf-8"
        )
    )
    cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    cell3b = next(src for src in cells if src.startswith("#@title 3B."))
    assert 'getattr(_prev_ctx, "upstream_sync", None)' in cell3b
    assert 'getattr(sys, "_optcg_active_colab_server", None)' in cell3b
    assert 'globals().get("ui_server")' in cell3b
    assert "_ACTIVE_COLAB_SERVER" in cell3b
    assert cell3b.index("_prev_srv.shutdown()") < cell3b.index("sys.modules.pop")
    assert cell3b.index("sys.modules.pop") < cell3b.index("from optcg_opt.ui_server import launch_colab_ui")
