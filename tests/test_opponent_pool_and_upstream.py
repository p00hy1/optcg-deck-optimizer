"""Tests for opponent_pool, upstream_sync, and parameterized setup_engine helpers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests

from optcg_opt.config import MetaOpponent
from optcg_opt.legality import CardCatalog
from optcg_opt.opponent_pool import (
    deck_l1_distance,
    enrich_meta_opponents_with_variants,
    select_diverse_decks,
    select_leader_variants,
)
from optcg_opt.upstream_sync import check_upstream_status, safe_sync_upstream

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / ".cache" / "artifacts"
CATALOG_PATH = ARTIFACTS / "legality-catalog.json"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import setup_engine


def _fp(cards: dict[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((k.upper(), int(v)) for k, v in cards.items() if int(v) > 0))


def _make_catalog(community: dict[str, list[dict[str, Any]]]) -> CardCatalog:
    return CardCatalog(
        cards={},
        banned_cards=frozenset(),
        banned_pairs=(),
        community_decks_by_leader=community,
        meta_shelf_decks=[],
    )


def _mock_response(payload: Any, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}")
    else:
        resp.raise_for_status.return_value = None
    return resp


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_git_repo(repo_dir: Path, initial_files: dict[str, str]) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test User")
    for rel, content in initial_files.items():
        path = repo_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-m", "initial")
    return _git(repo_dir, "rev-parse", "HEAD")


# ---------------------------------------------------------------------------
# opponent_pool.py
# ---------------------------------------------------------------------------


def test_deck_l1_distance_basic_and_normalization():
    assert deck_l1_distance({"OP01-001": 4, "OP01-002": 2}, {"OP01-001": 4, "OP01-002": 2}) == 0
    assert deck_l1_distance({"op01-001": 4, "OP01-002": 2}, {"OP01-001": 2, "OP01-003": 1}) == 5
    assert deck_l1_distance({"A": 4, "Z": 0}, {"B": 4}) == 8
    assert deck_l1_distance({}, {}) == 0


def test_select_diverse_decks_farthest_point_and_tiebreak():
    assert select_diverse_decks([], 3) == []
    assert select_diverse_decks([{"A": 4}], 0) == []
    assert select_diverse_decks([{"A": 4}], 5) == [0]

    decks = [
        {"A": 4},  # 0: anchor
        {"A": 4},  # 1: dist 0 to 0
        {"B": 4},  # 2: dist 8 to 0 (ties with 3 -> index 2 wins)
        {"C": 4},  # 3: dist 8 to 0, dist 8 to 2
        {"A": 3, "B": 1},  # 4: dist 2 to 0, dist 6 to 2, dist 6 to 3
    ]
    assert select_diverse_decks(decks, 3) == [0, 2, 3]
    assert select_diverse_decks(decks, 4) == [0, 2, 3, 4]
    assert select_diverse_decks(decks, 10) == [0, 2, 3, 4, 1]


def test_select_leader_variants_real_catalog_disjoint():
    catalog = CardCatalog.from_json(CATALOG_PATH)
    for leader_id in ("OP09-042", "OP18-060"):
        res = select_leader_variants(catalog, leader_id, train_k=4, blind_k=3, train_ratio=0.7)
        assert res["leader"] == leader_id
        assert res["blind_is_disjoint"] is True
        assert res["total_lists"] >= 7
        assert len(res["train_variants"]) == 4
        assert len(res["blind_variants"]) == 3

        train_ids = {v["id"] for v in res["train_variants"]}
        blind_ids = {v["id"] for v in res["blind_variants"]}
        assert train_ids.isdisjoint(blind_ids)

        train_fps = {_fp(v["cards"]) for v in res["train_variants"]}
        blind_fps = {_fp(v["cards"]) for v in res["blind_variants"]}
        assert train_fps.isdisjoint(blind_fps)

        # Default deck must be placed at train index 0
        assert res["train_variants"][0]["id"] == f"{leader_id}#0"
        assert "(default)" in res["train_variants"][0]["label"]
        for v in res["train_variants"] + res["blind_variants"]:
            assert set(v.keys()) == {"id", "label", "cards", "card_count"}
            assert v["card_count"] == 50


def test_select_leader_variants_edge_cases():
    empty_cat = _make_catalog({})
    r0 = select_leader_variants(empty_cat, "op99-001")
    assert r0 == {
        "leader": "OP99-001",
        "total_lists": 0,
        "blind_is_disjoint": False,
        "train_variants": [],
        "blind_variants": [],
    }

    one_cat = _make_catalog({"OP99-001": [{"id": "OP99-001#0", "isDefault": True, "cards": {"A": 4}}]})
    r1 = select_leader_variants(one_cat, "OP99-001")
    assert r1["total_lists"] == 1
    assert r1["blind_is_disjoint"] is False
    assert len(r1["train_variants"]) == 1
    assert len(r1["blind_variants"]) == 1
    assert r1["train_variants"][0]["cards"] == r1["blind_variants"][0]["cards"]
    assert r1["train_variants"][0]["cards"] is not r1["blind_variants"][0]["cards"]

    # Non-zero default entry moves to index 0 while preserving order of others
    three_cat = _make_catalog(
        {
            "OP99-002": [
                {"id": "OP99-002#A", "isDefault": False, "cards": {"A": 4}},
                {"id": "OP99-002#B", "isDefault": False, "cards": {"B": 4}},
                {"id": "OP99-002#DEF", "isDefault": True, "cards": {"C": 4}},
            ]
        }
    )
    r3 = select_leader_variants(three_cat, "OP99-002", train_k=4, blind_k=3, train_ratio=0.7)
    assert r3["blind_is_disjoint"] is True
    assert [v["id"] for v in r3["train_variants"]] == ["OP99-002#DEF", "OP99-002#A"]
    assert [v["id"] for v in r3["blind_variants"]] == ["OP99-002#B"]


def test_enrich_meta_opponents_with_variants():
    catalog = CardCatalog.from_json(CATALOG_PATH)
    custom_cards = {"OP09-001": 4, "OP09-002": 4}
    mirror_cards = {"OP18-065": 4, "OP18-066": 4}
    explicit_cards = {"ST01-001": 4}

    opps = [
        MetaOpponent(
            id="EXP#0",
            name="Explicit",
            leader="OP09-042",
            weight=0.2,
            variant_decks=[explicit_cards],
            variant_labels=["explicit-0"],
            blind_variant_decks=[{"ST01-002": 4}],
            blind_variant_labels=["explicit-blind-0"],
        ),
        MetaOpponent(
            id="MIRROR:OP18-060",
            name="Mirror",
            leader="OP18-060",
            weight=0.2,
            cards=mirror_cards,
            is_mirror=True,
        ),
        MetaOpponent(
            id="CUSTOM:my-buggy",
            name="Custom Buggy",
            leader="OP09-042",
            weight=0.2,
            cards=custom_cards,
            is_mirror=False,
        ),
        MetaOpponent(
            id="OP09-042#0",
            name="Buggy",
            leader="OP09-042",
            weight=0.2,
            cards=None,
            is_mirror=False,
        ),
        MetaOpponent(
            id="UNKNOWN#0",
            name="Unknown",
            leader="XX99-999",
            weight=0.2,
            cards=None,
            is_mirror=False,
        ),
    ]

    enriched = enrich_meta_opponents_with_variants(opps, catalog, train_k=4, blind_k=3)
    assert len(enriched) == 5

    # Explicit variant_decks preserved untouched (as a copy)
    assert enriched[0].variant_decks == [explicit_cards]
    assert enriched[0].variant_decks is not opps[0].variant_decks
    assert enriched[0].blind_variant_labels == ["explicit-blind-0"]

    # Mirror keeps opp.cards as variant 0 and fills up to 4 diverse train + 3 blind variants
    mir = enriched[1]
    assert mir.variant_decks is not None and len(mir.variant_decks) == 4
    assert mir.variant_decks[0] == mirror_cards
    assert mir.blind_variant_decks is not None and len(mir.blind_variant_decks) == 3
    assert {_fp(d) for d in mir.variant_decks}.isdisjoint({_fp(d) for d in mir.blind_variant_decks})

    # Custom single list stays single list for both train and blind
    cust = enriched[2]
    assert cust.variant_decks == [custom_cards]
    assert cust.blind_variant_decks == [custom_cards]

    # Catalog opponent gets rotated train & blind lists while keeping cards=None
    cat_opp = enriched[3]
    assert cat_opp.cards is None
    assert cat_opp.variant_decks is not None and len(cat_opp.variant_decks) == 4
    assert cat_opp.blind_variant_decks is not None and len(cat_opp.blind_variant_decks) == 3
    assert {_fp(d) for d in cat_opp.variant_decks}.isdisjoint(
        {_fp(d) for d in cat_opp.blind_variant_decks}
    )

    # Unknown leader with cards=None remains None
    unk = enriched[4]
    assert unk.variant_decks is None
    assert unk.blind_variant_decks is None


# ---------------------------------------------------------------------------
# upstream_sync.py
# ---------------------------------------------------------------------------


def test_check_upstream_status_online_and_offline(tmp_path: Path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "manifest.json").write_text(
        json.dumps({"pinnedSha": "aaa111", "modelRelease": "model-v74-ppo"}),
        encoding="utf-8",
    )

    def fake_get(url: str, **kwargs: Any) -> MagicMock:
        if url.endswith("/commits/main"):
            return _mock_response(
                {
                    "sha": "bbb222",
                    "commit": {
                        "message": "Update OP18 engine\n\nLong details here",
                        "committer": {"date": "2026-12-30T12:00:00Z"},
                    },
                }
            )
        if "/compare/aaa111...bbb222" in url:
            return _mock_response({"ahead_by": 7})
        if url.endswith("/releases"):
            return _mock_response(
                [
                    {"tag_name": "model-v75-ppo", "draft": False},
                    {"tag_name": "model-v99-ppo", "draft": True},
                    {"tag_name": "model-v76-ppo", "draft": False},
                    {"tag_name": "app-v1.2.3", "draft": False},
                ]
            )
        raise AssertionError(f"Unexpected URL: {url}")

    with patch("optcg_opt.upstream_sync.requests.get", side_effect=fake_get):
        status = check_upstream_status(artifacts)

    assert status["ok"] is True
    assert status["current_sha"] == "aaa111"
    assert status["latest_sha"] == "bbb222"
    assert status["commits_behind"] == 7
    assert status["current_model_release"] == "model-v74-ppo"
    assert status["latest_model_release"] == "model-v76-ppo"
    assert status["has_engine_update"] is True
    assert status["has_model_update"] is True
    assert status["latest_commit_message"] == "Update OP18 engine"
    assert status["latest_commit_date"] == "2026-12-30T12:00:00Z"
    assert isinstance(status["checked_at"], float)

    # Up-to-date / older upstream release case
    (artifacts / "manifest.json").write_text(
        json.dumps({"pinnedSha": "bbb222", "modelRelease": "model-v77-ppo"}),
        encoding="utf-8",
    )
    with patch("optcg_opt.upstream_sync.requests.get", side_effect=fake_get):
        up_to_date = check_upstream_status(artifacts)
    assert up_to_date["ok"] is True
    assert up_to_date["commits_behind"] == 0
    assert up_to_date["has_engine_update"] is False
    assert up_to_date["has_model_update"] is False

    # Offline fallback
    with patch(
        "optcg_opt.upstream_sync.requests.get",
        side_effect=requests.ConnectionError("offline"),
    ):
        offline = check_upstream_status(artifacts)
    assert offline["ok"] is False
    assert "offline" in offline["error"]
    assert offline["current_sha"] == "bbb222"
    assert offline["current_model_release"] == "model-v77-ppo"
    assert isinstance(offline["checked_at"], float)


def test_safe_sync_upstream_patch_conflict_preserves_cache(tmp_path: Path):
    repo_dir = tmp_path / "open-optcg"
    base_sha = _init_git_repo(repo_dir, {"engine.txt": "line1\nline2\nline3\n"})

    # Build a valid patch against base_sha
    (repo_dir / "engine.txt").write_text("line1\nPATCHED\nline3\n", encoding="utf-8")
    patch_text = subprocess.run(
        ["git", "diff"], cwd=repo_dir, capture_output=True, text=True, check=True
    ).stdout
    _git(repo_dir, "checkout", "--", "engine.txt")
    patch_path = tmp_path / "dynamic.patch"
    patch_path.write_text(patch_text, encoding="utf-8")

    # Advance repo with a conflicting upstream commit
    (repo_dir / "engine.txt").write_text("line1\nUPSTREAM_CONFLICT\nline3\n", encoding="utf-8")
    _git(repo_dir, "commit", "-am", "conflicting upstream change")
    conflict_sha = _git(repo_dir, "rev-parse", "HEAD")

    # Existing valid cache that must remain 100% untouched
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    orig_manifest = json.dumps({"pinnedSha": base_sha, "modelRelease": "model-v74-ppo"}, indent=2)
    (artifacts_dir / "manifest.json").write_text(orig_manifest, encoding="utf-8")
    (artifacts_dir / "mechanics-bundle.json").write_text('{"v": 1}', encoding="utf-8")

    with (
        patch.object(setup_engine, "PATCH_PATH", patch_path),
        patch.object(
            setup_engine,
            "build_and_cache",
            side_effect=AssertionError("build_and_cache must not run on patch conflict"),
        ),
    ):
        res = safe_sync_upstream(
            artifacts_dir,
            repo_dir,
            target_sha=conflict_sha,
            target_model_release="model-v75-ppo",
        )

    assert res["ok"] is False
    assert res["stage"] == "patch_check"
    assert res["rolled_back"] is True
    assert res["error"] == "Upstream changed conflicting files; existing cache preserved untouched."
    assert "patch failed" in res["detail"].lower()
    assert (artifacts_dir / "manifest.json").read_text(encoding="utf-8") == orig_manifest
    assert (artifacts_dir / "mechanics-bundle.json").read_text(encoding="utf-8") == '{"v": 1}'
    assert _git(repo_dir, "rev-parse", "HEAD") == conflict_sha


def test_safe_sync_upstream_success_atomic_replace_and_incomplete_staging(tmp_path: Path):
    repo_dir = tmp_path / "open-optcg"
    base_sha = _init_git_repo(repo_dir, {"engine.txt": "line1\nline2\nline3\n"})
    (repo_dir / "engine.txt").write_text("line1\nPATCHED\nline3\n", encoding="utf-8")
    patch_text = subprocess.run(
        ["git", "diff"], cwd=repo_dir, capture_output=True, text=True, check=True
    ).stdout
    _git(repo_dir, "checkout", "--", "engine.txt")
    patch_path = tmp_path / "dynamic.patch"
    patch_path.write_text(patch_text, encoding="utf-8")

    # Non-conflicting upstream change
    (repo_dir / "other.txt").write_text("new file\n", encoding="utf-8")
    _git(repo_dir, "add", "other.txt")
    _git(repo_dir, "commit", "-m", "compatible update")
    new_sha = _git(repo_dir, "rev-parse", "HEAD")

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    orig_manifest = json.dumps({"pinnedSha": base_sha, "modelRelease": "model-v74-ppo"}, indent=2)
    (artifacts_dir / "manifest.json").write_text(orig_manifest, encoding="utf-8")
    old_model_dir = artifacts_dir / "models" / "model-v74-ppo"
    old_model_dir.mkdir(parents=True)
    (old_model_dir / "scorer-model.json").write_text("old-model", encoding="utf-8")

    def fake_incomplete_build(cache_dir: Path, src_dir: Path, skip_build_if_cached: bool, **kw: Any):
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "manifest.json").write_text('{"bad": true}', encoding="utf-8")
        return {"bad": True}

    with (
        patch.object(setup_engine, "PATCH_PATH", patch_path),
        patch.object(setup_engine, "build_and_cache", side_effect=fake_incomplete_build),
    ):
        inc = safe_sync_upstream(
            artifacts_dir,
            repo_dir,
            target_sha=new_sha,
            target_model_release="model-v75-ppo",
        )
    assert inc["ok"] is False
    assert inc["stage"] == "verify_staging"
    assert inc["rolled_back"] is True
    assert (artifacts_dir / "manifest.json").read_text(encoding="utf-8") == orig_manifest

    seen_calls: list[dict[str, Any]] = []

    def fake_complete_build(
        cache_dir: Path,
        src_dir: Path,
        skip_build_if_cached: bool,
        *,
        target_sha: str | None = None,
        target_model_release: str | None = None,
    ) -> dict[str, Any]:
        seen_calls.append(
            {
                "cache_dir": cache_dir,
                "src_dir": src_dir,
                "skip": skip_build_if_cached,
                "target_sha": target_sha,
                "target_model_release": target_model_release,
            }
        )
        for p in setup_engine.required_artifacts(cache_dir, model_release=target_model_release):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"new:{p.name}", encoding="utf-8")
        manifest = {
            "pinnedSha": target_sha,
            "modelRelease": target_model_release,
            "libFile": setup_engine.lib_filename(),
            "modelAssets": ["scorer-model.json"],
        }
        (cache_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    with (
        patch.object(setup_engine, "PATCH_PATH", patch_path),
        patch.object(setup_engine, "build_and_cache", side_effect=fake_complete_build),
    ):
        ok = safe_sync_upstream(
            artifacts_dir,
            repo_dir,
            target_sha=new_sha,
            target_model_release="model-v75-ppo",
        )

    assert ok["ok"] is True
    assert ok["stage"] == "complete"
    assert ok["rolled_back"] is False
    assert len(seen_calls) == 1
    assert seen_calls[0]["cache_dir"] != artifacts_dir
    assert seen_calls[0]["src_dir"] != repo_dir
    assert seen_calls[0]["skip"] is False
    assert seen_calls[0]["target_sha"] == new_sha
    assert seen_calls[0]["target_model_release"] == "model-v75-ppo"

    new_manifest = json.loads((artifacts_dir / "manifest.json").read_text(encoding="utf-8"))
    assert new_manifest["pinnedSha"] == new_sha
    assert new_manifest["modelRelease"] == "model-v75-ppo"
    assert (artifacts_dir / "models" / "model-v75-ppo" / "scorer-model.json").read_text(
        encoding="utf-8"
    ) == "new:scorer-model.json"
    # Previous model dir preserved alongside new model dir
    assert (old_model_dir / "scorer-model.json").read_text(encoding="utf-8") == "old-model"


def test_setup_engine_parameterized_target_kwargs(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    rel = "model-v80-ppo"
    sha = "deadbeef" * 5
    req = setup_engine.required_artifacts(cache_dir, model_release=rel)
    assert cache_dir / "models" / rel / "scorer-model.json" in req

    for p in req:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("ok", encoding="utf-8")
    expected = {
        "pinnedSha": sha,
        "patchSha256": setup_engine.sha256_file(setup_engine.PATCH_PATH),
        "compactAssetsScriptSha256": setup_engine.sha256_file(setup_engine.COMPACT_ASSETS_SCRIPT),
        "catalogScriptSha256": setup_engine.sha256_file(setup_engine.CATALOG_SCRIPT),
        "modelRelease": rel,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(expected), encoding="utf-8")
    assert setup_engine.is_cache_valid(cache_dir, expected) is True

    with patch.object(
        setup_engine, "ensure_open_optcg_repo", side_effect=AssertionError("should hit cache")
    ):
        got = setup_engine.build_and_cache(
            cache_dir,
            tmp_path / "src",
            skip_build_if_cached=True,
            target_sha=sha,
            target_model_release=rel,
        )
    assert got == expected

    # download_model_release queries custom tag URL
    seen_urls: list[str] = []

    def fake_get(url: str, **kwargs: Any) -> MagicMock:
        seen_urls.append(url)
        return _mock_response(
            {
                "assets": [
                    {
                        "name": "scorer-model.json",
                        "size": 10,
                        "browser_download_url": "https://example.com/scorer-model.json",
                    }
                ]
            }
        )

    models_out = tmp_path / "models_dl"
    with (
        patch.object(setup_engine.requests, "get", side_effect=fake_get),
        patch.object(
            setup_engine,
            "download_file",
            side_effect=lambda url, dest: dest.write_text("0123456789", encoding="utf-8"),
        ),
    ):
        assets = setup_engine.download_model_release(models_out, model_release=rel)
    assert assets == ["scorer-model.json"]
    assert seen_urls == [f"https://api.github.com/repos/daavoo/open-optcg/releases/tags/{rel}"]

    with (
        pytest.raises(RuntimeError, match=rel),
        patch.object(
            setup_engine.requests,
            "get",
            return_value=_mock_response({"assets": []}),
        ),
    ):
        setup_engine.download_model_release(tmp_path / "empty_dl", model_release=rel)
