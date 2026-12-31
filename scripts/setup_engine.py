"""Bootstrap, patch, build, and cache open-optcg engine + model-v74-ppo assets.

Designed to cache compiled artifacts in Google Drive (or a local `.cache/` dir)
keyed by pinned commit SHA + patch SHA256 so repeat Colab sessions boot quickly
without recompiling Rust.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import requests

OPEN_OPTCG_REPO = "https://github.com/daavoo/open-optcg.git"
PINNED_SHA = "597680d663c42df35d95c61cc68e5aa30b0cf77c"
MODEL_RELEASE_TAG = "model-v74-ppo"
GITHUB_RELEASE_API = f"https://api.github.com/repos/daavoo/open-optcg/releases/tags/{MODEL_RELEASE_TAG}"

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCH_PATH = REPO_ROOT / "patches" / "open_optcg_dynamic_decks.patch"
CATALOG_SCRIPT = REPO_ROOT / "scripts" / "export_legality_catalog.ts"
COMPACT_ASSETS_SCRIPT = REPO_ROOT / "scripts" / "export_compact_assets_nowasm.ts"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[setup] $ {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, cwd=cwd, env=env, check=True)
    except OSError as exc:
        if exc.errno == 8:  # ENOEXEC: shebang-less shell shim such as nvm pnpm
            resolved = shutil.which(cmd[0], path=(env or os.environ).get("PATH"))
            if resolved:
                subprocess.run(["sh", resolved, *cmd[1:]], cwd=cwd, env=env, check=True)
                return
        raise


def lib_filename() -> str:
    return "libopen_optcg_native.dylib" if sys.platform == "darwin" else "libopen_optcg_native.so"


def required_artifacts(cache_dir: Path, *, model_release: str | None = None) -> list[Path]:
    release = (model_release or MODEL_RELEASE_TAG).strip()
    return [
        cache_dir / lib_filename(),
        cache_dir / "mechanics-bundle.json",
        cache_dir / "compact-assets.json",
        cache_dir / "legality-catalog.json",
        cache_dir / "models" / release / "scorer-model.json",
    ]


MANIFEST_HASH_KEYS = (
    "pinnedSha",
    "patchSha256",
    "compactAssetsScriptSha256",
    "catalogScriptSha256",
    "modelRelease",
)


def is_cache_valid(cache_dir: Path, expected_meta: dict[str, str]) -> bool:
    meta_path = cache_dir / "manifest.json"
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(meta, dict):
        return False
    for key in MANIFEST_HASH_KEYS:
        expected_val = expected_meta.get(key)
        if not expected_val or meta.get(key) != expected_val:
            return False
    rel = expected_meta.get("modelRelease") or MODEL_RELEASE_TAG
    return all(
        p.is_file() and p.stat().st_size > 0
        for p in required_artifacts(cache_dir, model_release=rel)
    )


def ensure_open_optcg_repo(src_dir: Path, *, target_sha: str | None = None) -> None:
    sha = (target_sha or PINNED_SHA).strip()
    if not (src_dir / ".git").exists():
        src_dir.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", OPEN_OPTCG_REPO, str(src_dir)])
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=src_dir, capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != sha:
        run(["git", "fetch", "origin"], cwd=src_dir)
        run(["git", "checkout", sha], cwd=src_dir)


def apply_patch_idempotent(src_dir: Path, patch_path: Path) -> None:
    check_rev = subprocess.run(
        ["git", "apply", "--reverse", "--check", str(patch_path)],
        cwd=src_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if check_rev.returncode == 0:
        print("[setup] Dynamic-deck patch already applied.", flush=True)
        return
    check_fwd = subprocess.run(
        ["git", "apply", "--check", str(patch_path)],
        cwd=src_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if check_fwd.returncode != 0:
        raise RuntimeError(
            f"Patch failed --check:\nstdout: {check_fwd.stdout}\nstderr: {check_fwd.stderr}"
        )
    run(["git", "apply", str(patch_path)], cwd=src_dir)


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    os.replace(tmp, dest)


def download_model_release(models_dir: Path, *, model_release: str | None = None) -> list[str]:
    release_tag = (model_release or MODEL_RELEASE_TAG).strip()
    release_api = (
        GITHUB_RELEASE_API
        if release_tag == MODEL_RELEASE_TAG
        else f"https://api.github.com/repos/daavoo/open-optcg/releases/tags/{release_tag}"
    )
    models_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    resp = requests.get(release_api, headers=headers, timeout=60)
    resp.raise_for_status()
    release = resp.json()
    downloaded: list[str] = []
    for asset in release.get("assets", []):
        name = asset["name"]
        if not (name == "scorer-model.json" or name.startswith("scorer-adapter-")):
            continue
        dest = models_dir / name
        expected_size = int(asset.get("size", 0))
        if dest.is_file() and expected_size > 0 and dest.stat().st_size == expected_size:
            downloaded.append(name)
            continue
        print(f"[setup] Downloading {name} ({expected_size / 1e6:.2f} MB)...", flush=True)
        download_file(asset["browser_download_url"], dest)
        downloaded.append(name)
    if "scorer-model.json" not in downloaded:
        raise RuntimeError(f"Release {release_tag} did not contain scorer-model.json")
    return sorted(downloaded)


def build_and_cache(
    cache_dir: Path,
    src_dir: Path,
    skip_build_if_cached: bool,
    *,
    target_sha: str | None = None,
    target_model_release: str | None = None,
) -> dict[str, str]:
    sha = (target_sha or PINNED_SHA).strip()
    release_tag = (target_model_release or MODEL_RELEASE_TAG).strip()
    expected_meta = {
        "pinnedSha": sha,
        "patchSha256": sha256_file(PATCH_PATH),
        "compactAssetsScriptSha256": sha256_file(COMPACT_ASSETS_SCRIPT),
        "catalogScriptSha256": sha256_file(CATALOG_SCRIPT),
        "modelRelease": release_tag,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    if skip_build_if_cached and is_cache_valid(cache_dir, expected_meta):
        print(f"[setup] Cache hit at {cache_dir}; reusing built engine and models.", flush=True)
        return json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))

    ensure_open_optcg_repo(src_dir, target_sha=sha)
    apply_patch_idempotent(src_dir, PATCH_PATH)

    if not (src_dir / "node_modules").exists():
        run(["pnpm", "install", "--frozen-lockfile"], cwd=src_dir)

    dist_dir = src_dir / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    run(["pnpm", "mechanics:export"], cwd=src_dir)
    run(
        ["pnpm", "exec", "tsx", str(COMPACT_ASSETS_SCRIPT), str(dist_dir / "compact-assets.json")],
        cwd=src_dir,
    )
    catalog_out = dist_dir / "legality-catalog.json"
    run(["pnpm", "exec", "tsx", str(CATALOG_SCRIPT), str(catalog_out)], cwd=src_dir)
    run(
        [
            "cargo",
            "build",
            "--release",
            "--manifest-path",
            "rust/Cargo.toml",
            "-p",
            "open-optcg-native",
        ],
        cwd=src_dir,
    )

    built_lib = src_dir / "rust" / "target" / "release" / lib_filename()
    if not built_lib.is_file():
        raise RuntimeError(f"Expected compiled library at {built_lib}")

    for src, dst_name in [
        (built_lib, lib_filename()),
        (dist_dir / "mechanics-bundle.json", "mechanics-bundle.json"),
        (dist_dir / "compact-assets.json", "compact-assets.json"),
        (catalog_out, "legality-catalog.json"),
    ]:
        tmp = cache_dir / f"{dst_name}.tmp"
        shutil.copy2(src, tmp)
        os.replace(tmp, cache_dir / dst_name)

    models_dir = cache_dir / "models" / release_tag
    assets_list = download_model_release(models_dir, model_release=release_tag)

    manifest = {
        **expected_meta,
        "libFile": lib_filename(),
        "modelAssets": assets_list,
    }
    tmp_manifest = cache_dir / "manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, cache_dir / "manifest.json")
    print(f"[setup] Cached all engine + model artifacts to {cache_dir}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/cache open-optcg engine and model-v74-ppo assets.")
    parser.add_argument("--cache-dir", required=True, help="Directory to store/reuse built artifacts.")
    parser.add_argument(
        "--open-optcg-dir",
        default=str(REPO_ROOT / ".cache" / "open-optcg"),
        help="Checkout path for daavoo/open-optcg.",
    )
    parser.add_argument(
        "--skip-build-if-cached",
        action="store_true",
        default=True,
        help="Reuse cached artifacts when manifest hashes match.",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Ignore existing cache and rebuild everything.",
    )
    args = parser.parse_args()
    build_and_cache(
        Path(args.cache_dir).resolve(),
        Path(args.open_optcg_dir).resolve(),
        skip_build_if_cached=not args.force_rebuild,
    )


if __name__ == "__main__":
    main()
