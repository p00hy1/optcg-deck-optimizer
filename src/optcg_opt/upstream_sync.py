"""Safe upstream update checks and isolated patch-gated sync for daavoo/open-optcg."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCH_PATH = REPO_ROOT / "patches" / "open_optcg_dynamic_decks.patch"
UPSTREAM_REPO = "daavoo/open-optcg"
GITHUB_API_BASE = f"https://api.github.com/repos/{UPSTREAM_REPO}"
_MODEL_RELEASE_RE = re.compile(r"^model-v(\d+)-ppo$")
_SAFE_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


class _InstallRollbackError(OSError):
    """Raised when staged artifact installation fails, carrying rollback status."""

    def __init__(self, cause: OSError, *, rollback_ok: bool, backup_dir: Path) -> None:
        super().__init__(cause.errno, str(cause))
        self.__cause__ = cause
        self.rollback_ok = rollback_ok
        self.backup_dir = backup_dir


def validate_sync_targets(
    target_sha: str | None,
    target_model_release: str | None,
) -> tuple[str | None, str | None]:
    """Validate optional commit SHA and model release tag against CLI/path/URL injection."""
    clean_sha: str | None = None
    if target_sha is not None:
        if not isinstance(target_sha, str):
            raise ValueError(f"Invalid target_sha type: {type(target_sha).__name__}")
        candidate = target_sha.strip()
        if not candidate or not _SAFE_SHA_RE.fullmatch(candidate):
            raise ValueError(f"Invalid target_sha {target_sha!r}; expected 7-40 hex chars.")
        clean_sha = candidate

    clean_rel: str | None = None
    if target_model_release is not None:
        if not isinstance(target_model_release, str):
            raise ValueError(
                f"Invalid target_model_release type: {type(target_model_release).__name__}"
            )
        candidate = target_model_release.strip()
        if not candidate or not _MODEL_RELEASE_RE.fullmatch(candidate):
            raise ValueError(
                f"Invalid target_model_release {target_model_release!r}; "
                "expected 'model-v<N>-ppo'."
            )
        clean_rel = candidate

    return clean_sha, clean_rel


def _github_headers() -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _read_manifest(artifacts_dir: Path) -> tuple[str | None, str | None]:
    manifest_path = artifacts_dir / "manifest.json"
    if not manifest_path.is_file():
        return None, None
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    if not isinstance(raw, dict):
        return None, None
    sha = raw.get("pinnedSha")
    rel = raw.get("modelRelease")
    return (str(sha) if sha else None, str(rel) if rel else None)


def _parse_model_version(tag: str | None) -> int | None:
    if not tag:
        return None
    m = _MODEL_RELEASE_RE.match(tag.strip())
    return int(m.group(1)) if m else None


def _load_setup_engine() -> ModuleType:
    existing = sys.modules.get("setup_engine")
    if existing is not None:
        return existing
    script_path = REPO_ROOT / "scripts" / "setup_engine.py"
    spec = importlib.util.spec_from_file_location("setup_engine", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load setup_engine from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["setup_engine"] = mod
    spec.loader.exec_module(mod)
    return mod


def check_upstream_status(artifacts_dir: Path, *, timeout_s: float = 15.0) -> dict[str, Any]:
    """Query GitHub for latest ``daavoo/open-optcg`` commit and PPO model release."""
    checked_at = time.time()
    current_sha, current_model_release = _read_manifest(artifacts_dir)
    headers = _github_headers()
    try:
        commit_resp = requests.get(
            f"{GITHUB_API_BASE}/commits/main",
            headers=headers,
            timeout=timeout_s,
        )
        commit_resp.raise_for_status()
        commit_data = commit_resp.json()
        if not isinstance(commit_data, dict):
            raise TypeError("Unexpected commit response payload.")

        latest_sha = str(commit_data.get("sha") or "") or None
        commit_obj = commit_data.get("commit") if isinstance(commit_data.get("commit"), dict) else {}
        raw_msg = str(commit_obj.get("message") or "")
        latest_commit_message = raw_msg.splitlines()[0].strip() if raw_msg else ""
        committer = commit_obj.get("committer") or commit_obj.get("author") or {}
        latest_commit_date = (
            str(committer.get("date") or "") if isinstance(committer, dict) else ""
        )

        commits_behind: int | None = None
        if current_sha and latest_sha:
            if current_sha == latest_sha:
                commits_behind = 0
            else:
                try:
                    cmp_resp = requests.get(
                        f"{GITHUB_API_BASE}/compare/{current_sha}...{latest_sha}",
                        headers=headers,
                        timeout=timeout_s,
                    )
                    cmp_resp.raise_for_status()
                    cmp_data = cmp_resp.json()
                    if isinstance(cmp_data, dict) and cmp_data.get("ahead_by") is not None:
                        commits_behind = int(cmp_data["ahead_by"])
                except (requests.RequestException, ValueError, TypeError, KeyError):
                    commits_behind = None

        rel_resp = requests.get(
            f"{GITHUB_API_BASE}/releases",
            params={"per_page": 100},
            headers=headers,
            timeout=timeout_s,
        )
        rel_resp.raise_for_status()
        releases = rel_resp.json()
        if not isinstance(releases, list):
            raise TypeError("Unexpected releases response payload.")

        best_ver = -1
        latest_model_release: str | None = None
        for release in releases:
            if not isinstance(release, dict) or release.get("draft"):
                continue
            tag = str(release.get("tag_name") or "").strip()
            ver = _parse_model_version(tag)
            if ver is not None and ver > best_ver:
                best_ver = ver
                latest_model_release = tag

        cur_ver = _parse_model_version(current_model_release)
        if latest_model_release is None:
            has_model_update = False
        elif cur_ver is not None:
            has_model_update = best_ver > cur_ver
        else:
            has_model_update = latest_model_release != current_model_release

        return {
            "ok": True,
            "current_sha": current_sha,
            "latest_sha": latest_sha,
            "commits_behind": commits_behind,
            "current_model_release": current_model_release,
            "latest_model_release": latest_model_release,
            "has_engine_update": bool(latest_sha and current_sha != latest_sha),
            "has_model_update": has_model_update,
            "latest_commit_message": latest_commit_message,
            "latest_commit_date": latest_commit_date,
            "checked_at": checked_at,
        }
    except (requests.RequestException, ValueError, KeyError, TypeError, OSError) as exc:
        return {
            "ok": False,
            "error": str(exc),
            "current_sha": current_sha,
            "current_model_release": current_model_release,
            "checked_at": checked_at,
        }


def _copy_staging_to_sibling(staging_cache: Path, stage_sibling: Path) -> None:
    for item in staging_cache.iterdir():
        if item.name.startswith(".optcg_sync_"):
            continue
        dest = stage_sibling / item.name
        if item.is_dir():
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)


def _install_staged_artifacts(
    stage_sibling: Path,
    artifacts_dir: Path,
    backup_dir: Path,
    target_model_release: str,
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    models_root = artifacts_dir / "models"
    dst_model_dir = models_root / target_model_release
    if (
        not dst_model_dir.resolve().is_relative_to(models_root.resolve())
        or dst_model_dir.resolve() == models_root.resolve()
    ):
        raise ValueError(f"Refusing unsafe model release path: {target_model_release!r}")
    staged_models_root = stage_sibling / "models"
    staged_model_dir = staged_models_root / target_model_release
    if staged_models_root.exists() and (
        not staged_model_dir.resolve().is_relative_to(staged_models_root.resolve())
        or staged_model_dir.resolve() == staged_models_root.resolve()
    ):
        raise ValueError(f"Refusing unsafe staged model release path: {target_model_release!r}")

    replaced: list[tuple[Path, Path | None]] = []
    try:
        # Install non-manifest top-level files first.
        for item in sorted(stage_sibling.iterdir(), key=lambda p: p.name):
            if item.name in ("manifest.json", "models") or item.name.startswith(".optcg_sync_"):
                continue
            dst = artifacts_dir / item.name
            if dst.exists() or dst.is_symlink():
                bak: Path | None = backup_dir / item.name
                os.replace(dst, bak)
                replaced.append((dst, bak))
            else:
                replaced.append((dst, None))
            os.replace(item, dst)

        # Install the target model release directory atomically.
        if staged_model_dir.is_dir():
            models_root.mkdir(parents=True, exist_ok=True)
            if dst_model_dir.exists() or dst_model_dir.is_symlink():
                bak_root = backup_dir / "models"
                bak_root.mkdir(parents=True, exist_ok=True)
                bak_model_dir: Path | None = bak_root / target_model_release
                os.replace(dst_model_dir, bak_model_dir)
                replaced.append((dst_model_dir, bak_model_dir))
            else:
                replaced.append((dst_model_dir, None))
            os.replace(staged_model_dir, dst_model_dir)

        # Replace manifest.json last so readers only see the new manifest once assets are in place.
        staged_manifest = stage_sibling / "manifest.json"
        dst_manifest = artifacts_dir / "manifest.json"
        if dst_manifest.exists() or dst_manifest.is_symlink():
            bak_manifest: Path | None = backup_dir / "manifest.json"
            os.replace(dst_manifest, bak_manifest)
            replaced.append((dst_manifest, bak_manifest))
        else:
            replaced.append((dst_manifest, None))
        os.replace(staged_manifest, dst_manifest)
    except OSError as exc:
        rollback_ok = True
        for dst, bak in reversed(replaced):
            try:
                if dst.is_dir() and not dst.is_symlink():
                    shutil.rmtree(dst)
                elif dst.exists() or dst.is_symlink():
                    dst.unlink(missing_ok=True)
                if bak is not None and (bak.exists() or bak.is_symlink()):
                    os.replace(bak, dst)
            except OSError:
                rollback_ok = False
        raise _InstallRollbackError(exc, rollback_ok=rollback_ok, backup_dir=backup_dir) from exc


def safe_sync_upstream(
    artifacts_dir: Path,
    open_optcg_dir: Path,
    *,
    target_sha: str | None = None,
    target_model_release: str | None = None,
) -> dict[str, Any]:
    """Safely test-patch, stage-build, and atomically install an upstream engine update."""
    artifacts_dir = Path(artifacts_dir).resolve()
    open_optcg_dir = Path(open_optcg_dir).resolve()
    se = _load_setup_engine()
    patch_path = Path(getattr(se, "PATCH_PATH", PATCH_PATH))

    try:
        target_sha, target_model_release = validate_sync_targets(target_sha, target_model_release)
    except ValueError as exc:
        return {
            "ok": False,
            "stage": "validate_target",
            "rolled_back": True,
            "error": str(exc),
        }

    if target_sha is None or target_model_release is None:
        status = check_upstream_status(artifacts_dir)
        if not status.get("ok"):
            return {
                "ok": False,
                "stage": "check_upstream",
                "rolled_back": True,
                "error": str(status.get("error") or "Failed to query upstream status."),
                "status": status,
            }
        target_sha = target_sha or status.get("latest_sha")
        target_model_release = target_model_release or status.get("latest_model_release")

    if not target_sha:
        return {
            "ok": False,
            "stage": "resolve_target",
            "rolled_back": True,
            "error": "No target_sha provided or discovered from upstream.",
        }

    if not target_model_release:
        _, current_rel = _read_manifest(artifacts_dir)
        target_model_release = current_rel or str(se.MODEL_RELEASE_TAG)

    try:
        validated_sha, validated_rel = validate_sync_targets(target_sha, target_model_release)
    except ValueError as exc:
        return {
            "ok": False,
            "stage": "validate_target",
            "rolled_back": True,
            "error": str(exc),
        }
    assert validated_sha is not None and validated_rel is not None
    target_sha = validated_sha
    target_model_release = validated_rel

    cargo_bin = Path.home() / ".cargo" / "bin"
    if cargo_bin.is_dir():
        cargo_bin_str = str(cargo_bin)
        path_val = os.environ.get("PATH", "")
        path_parts = path_val.split(os.pathsep) if path_val else []
        if cargo_bin_str not in path_parts:
            os.environ["PATH"] = os.pathsep.join([cargo_bin_str, *path_parts])

    try:
        with tempfile.TemporaryDirectory(prefix="optcg_upstream_sync_") as tmpdir:
            tmp_root = Path(tmpdir)
            isolated_src = tmp_root / "open-optcg"
            staging_cache = tmp_root / "artifacts"

            if (open_optcg_dir / ".git").exists():
                subprocess.run(
                    ["git", "clone", "--no-hardlinks", str(open_optcg_dir), str(isolated_src)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
            else:
                subprocess.run(
                    ["git", "clone", str(se.OPEN_OPTCG_REPO), str(isolated_src)],
                    capture_output=True,
                    text=True,
                    check=True,
                )

            has_commit = subprocess.run(
                ["git", "cat-file", "-e", f"{target_sha}^{{commit}}"],
                cwd=isolated_src,
                capture_output=True,
                text=True,
                check=False,
            )
            if has_commit.returncode != 0:
                subprocess.run(
                    ["git", "fetch", str(se.OPEN_OPTCG_REPO), target_sha],
                    cwd=isolated_src,
                    capture_output=True,
                    text=True,
                    check=True,
                )

            resolved = subprocess.run(
                ["git", "rev-parse", "--verify", f"{target_sha}^{{commit}}"],
                cwd=isolated_src,
                capture_output=True,
                text=True,
                check=True,
            )
            full_sha, _ = validate_sync_targets(resolved.stdout.strip(), None)
            assert full_sha is not None
            target_sha = full_sha

            subprocess.run(
                ["git", "checkout", "--detach", "--force", full_sha, "--"],
                cwd=isolated_src,
                capture_output=True,
                text=True,
                check=True,
            )

            patch_check = subprocess.run(
                ["git", "apply", "--check", str(patch_path)],
                cwd=isolated_src,
                capture_output=True,
                text=True,
                check=False,
            )
            if patch_check.returncode != 0:
                detail = (patch_check.stderr or patch_check.stdout).strip()
                return {
                    "ok": False,
                    "stage": "patch_check",
                    "rolled_back": True,
                    "error": (
                        "Upstream changed conflicting files; "
                        "existing cache preserved untouched."
                    ),
                    "detail": detail,
                    "target_sha": full_sha,
                    "target_model_release": target_model_release,
                }

            se.build_and_cache(
                staging_cache,
                isolated_src,
                skip_build_if_cached=False,
                target_sha=full_sha,
                target_model_release=target_model_release,
            )

            required = se.required_artifacts(staging_cache, model_release=target_model_release)
            missing = [
                str(p.relative_to(staging_cache))
                for p in required
                if not p.is_file() or p.stat().st_size == 0
            ]
            staged_manifest = staging_cache / "manifest.json"
            if not staged_manifest.is_file() or staged_manifest.stat().st_size == 0:
                missing.append("manifest.json")
            if missing:
                return {
                    "ok": False,
                    "stage": "verify_staging",
                    "rolled_back": True,
                    "error": f"Staging build incomplete; missing artifacts: {missing}",
                    "target_sha": full_sha,
                    "target_model_release": target_model_release,
                }

            manifest_data = json.loads(staged_manifest.read_text(encoding="utf-8"))
            if not isinstance(manifest_data, dict):
                raise TypeError("Staged manifest.json must be a JSON object.")
            manifest_data["syncedFromUpstream"] = True
            tmp_manifest = staging_cache / "manifest.json.tmp"
            tmp_manifest.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_manifest, staged_manifest)
            manifest = manifest_data

            artifacts_dir.mkdir(parents=True, exist_ok=True)
            stage_sibling = Path(
                tempfile.mkdtemp(prefix=".optcg_sync_stage_", dir=artifacts_dir)
            )
            backup_dir = Path(
                tempfile.mkdtemp(prefix=".optcg_sync_bak_", dir=artifacts_dir)
            )
            rollback_ok = True
            try:
                _copy_staging_to_sibling(staging_cache, stage_sibling)
                _install_staged_artifacts(
                    stage_sibling,
                    artifacts_dir,
                    backup_dir,
                    target_model_release,
                )
            except _InstallRollbackError as exc:
                rollback_ok = exc.rollback_ok
                if not rollback_ok:
                    return {
                        "ok": False,
                        "stage": "install",
                        "rolled_back": False,
                        "backup_dir": str(backup_dir),
                        "error": (
                            f"Artifact install and rollback failed ({exc}); "
                            f"original backups preserved at {backup_dir}"
                        ),
                        "target_sha": full_sha,
                        "target_model_release": target_model_release,
                    }
                raise
            finally:
                shutil.rmtree(stage_sibling, ignore_errors=True)
                if rollback_ok:
                    shutil.rmtree(backup_dir, ignore_errors=True)

            return {
                "ok": True,
                "stage": "complete",
                "rolled_back": False,
                "target_sha": full_sha,
                "target_model_release": target_model_release,
                "manifest": manifest,
            }
    except (
        OSError,
        subprocess.CalledProcessError,
        requests.RequestException,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
    ) as exc:
        detail = ""
        if isinstance(exc, subprocess.CalledProcessError):
            detail = (exc.stderr or exc.stdout or "").strip()
        res: dict[str, Any] = {
            "ok": False,
            "stage": "sync",
            "rolled_back": True,
            "error": str(exc),
            "target_sha": target_sha,
            "target_model_release": target_model_release,
        }
        if detail:
            res["detail"] = detail
        return res
