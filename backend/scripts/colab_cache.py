"""Colab helpers: keep the image corpus on Colab's fast disk, and downloaded models on Google Drive.

    python scripts/colab_cache.py images --src DRIVE_IMAGES --zip DRIVE_ZIP --dest LOCAL_DIR
    python scripts/colab_cache.py models --cache-dir DRIVE_DIR google/owlv2-base-patch16-ensemble ...
    python scripts/colab_cache.py frames --src DATASET/data_seq/UAV123 --dest LOCAL_DIR --every 3
    python scripts/colab_cache.py frames --src DATASET/data_seq/UAV123 --dest LOCAL_DIR --index INDEX_DIR

``images``: unpacks one zip from Drive (fast) instead of reading thousands of single files (slow). The
first run has no zip yet, so it copies the files one by one and then saves the zip. Images added to or
deleted from the Drive folder later are picked up by name.

``models``: restores each Hugging Face model from a .tar on Drive, or downloads it once and saves the .tar.

``frames``: makes a folder of links to some frames of a dataset with one folder per video (no copies):
every Nth frame, or exactly the ones an index was made from.

A problem while *saving* to Drive (e.g. no space left) only prints a warning: the session still works.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}  # as in app/image_search.py
COPY_WORKERS = 32          # Drive is slow per file, so many small copies run at once
REZIP_AFTER_CHANGES = 200  # below this, new images are just copied again each session
MAX_FAILED_SHARE = 0.01
MAX_REMOVED_SHARE = 0.2
TMP_DIR = Path("/content") if Path("/content").is_dir() else Path("/tmp")
# Weights in other formats; skipped when the model also has .safetensors, which is what gets loaded.
OTHER_WEIGHTS = ["*.bin", "*.h5", "*.msgpack", "*.onnx", "*.ot", "*.pt", "*.pth", "*.gguf", "*.tflite"]


def list_images(root: Path) -> set[str]:
    """Relative paths of the images under ``root``. Only lists folders: no per-file access."""
    found: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            if not name.startswith(".") and Path(name).suffix.lower() in IMAGE_EXTENSIONS:
                found.add((Path(dirpath) / name).relative_to(root).as_posix())
    return found


def save_to_drive(local: Path, target: Path) -> bool:
    """Copy a finished file to Drive under a temporary name, then rename it, so a half copy is never used."""
    part = target.with_name(target.name + ".part")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, part)
        if part.stat().st_size != local.stat().st_size:
            raise OSError("the copy on Drive is incomplete")
        os.replace(part, target)
        return True
    except OSError as exc:
        print(f"WARNING: could not save {target.name} to Drive ({exc}). Is your Drive full? "
              "This session still works, but the next one starts slowly again.")
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def copy_missing(src: Path, dest: Path, names: list[str]) -> list[str]:
    """Copy ``names`` from ``src`` to ``dest`` in parallel; returns the ones that failed twice."""

    def one(name: str) -> None:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name("." + target.name + ".part")  # hidden: never mistaken for an image
        for attempt in (1, 2):
            try:
                shutil.copyfile(src / name, part)
                os.replace(part, target)
                return
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1)

    failed: list[str] = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=COPY_WORKERS) as pool:
        jobs = {pool.submit(one, name): name for name in names}
        for done, job in enumerate(as_completed(jobs), start=1):
            if job.exception() is not None:
                failed.append(jobs[job])
            if done % 500 == 0 or done == len(names):
                rate = done / max(time.perf_counter() - started, 1e-6)
                left = (len(names) - done) / rate / 60
                print(f"  copied {done:,} / {len(names):,} images (about {left:.0f} min left)", flush=True)
    return failed


def prepare_images(src: Path, zip_path: Path, dest: Path) -> None:
    started = time.perf_counter()
    if not src.is_dir():
        raise SystemExit(f"Image folder not found: {src}")
    dest.mkdir(parents=True, exist_ok=True)

    have_zip = zip_path.is_file()
    if have_zip and not list_images(dest):
        print(f"Copying {zip_path.name} from Drive ({zip_path.stat().st_size / 1e9:.1f} GB) ...", flush=True)
        local_zip = TMP_DIR / "images_from_drive.zip"
        try:
            shutil.copyfile(zip_path, local_zip)
            print("Unpacking ...", flush=True)
            with zipfile.ZipFile(local_zip) as archive:
                archive.extractall(dest)
        except (OSError, zipfile.BadZipFile) as exc:
            print(f"WARNING: could not use {zip_path.name} ({exc}). Copying the images one by one instead.")
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True, exist_ok=True)
            have_zip = False
        finally:
            local_zip.unlink(missing_ok=True)

    print("Comparing with the image folder on Drive ...", flush=True)
    on_drive, local = list_images(src), list_images(dest)
    removed = local - on_drive
    if len(removed) > MAX_REMOVED_SHARE * max(len(local), 1):
        # Far more likely a Drive hiccup than a real clean-up, so nothing is dropped.
        print(f"WARNING: {len(removed):,} of {len(local):,} images were not listed by Drive; keeping them. "
              f"If you really deleted them, delete {zip_path} and run this again in a new session.")
        removed = set()
    for name in removed:
        (dest / name).unlink(missing_ok=True)

    missing = sorted(on_drive - local)
    failed: list[str] = []
    if missing:
        if not have_zip:
            print("First time: copying every image from Drive. This is slow, but only happens once.", flush=True)
        failed = copy_missing(src, dest, missing)
    if len(failed) > MAX_FAILED_SHARE * max(len(on_drive), 1):
        raise SystemExit(f"{len(failed):,} images could not be read from Drive (e.g. {failed[0]}). "
                         "Run this cell again: it continues where it stopped.")
    if failed:
        print(f"WARNING: skipped {len(failed)} unreadable image(s), e.g. {failed[0]}")

    changes = len(missing) - len(failed) + len(removed)
    names = sorted(list_images(dest))
    if names and (not have_zip or changes >= REZIP_AFTER_CHANGES):
        print(f"Saving {len(names):,} images to {zip_path.name} on Drive for next time ...", flush=True)
        new_zip = TMP_DIR / "images_to_drive.zip"
        try:
            # Images are compressed already, so they are stored as they are (much faster).
            with zipfile.ZipFile(new_zip, "w", zipfile.ZIP_STORED, strict_timestamps=False) as archive:
                for name in names:
                    archive.write(dest / name, name)
            save_to_drive(new_zip, zip_path)
        except OSError as exc:
            print(f"WARNING: could not create the zip ({exc}). This session still works.")
        finally:
            new_zip.unlink(missing_ok=True)

    print(f"Ready: {len(names):,} images in {dest} ({time.perf_counter() - started:.0f}s).")


def prepare_models(cache_dir: Path, repos: list[str]) -> None:
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE

    hub = Path(HF_HUB_CACHE)
    hub.mkdir(parents=True, exist_ok=True)
    for repo in repos:
        folder = "models--" + repo.replace("/", "--")  # the folder name Hugging Face uses
        archive = cache_dir / f"{folder}.tar"
        local_tar = TMP_DIR / f"{folder}.tar"
        try:
            if (hub / folder / "snapshots").is_dir() and archive.is_file():
                print(f"{repo}: already on this machine.")
                continue
            if archive.is_file():
                print(f"{repo}: copying from Drive ({archive.stat().st_size / 1e9:.1f} GB) ...", flush=True)
                try:
                    shutil.copyfile(archive, local_tar)
                    with tarfile.open(local_tar) as tar:
                        tar.extractall(hub, filter="data")
                    continue
                except (OSError, tarfile.TarError) as exc:
                    print(f"WARNING: could not use the copy on Drive ({exc}). Downloading it again.")
                    shutil.rmtree(hub / folder, ignore_errors=True)
            print(f"{repo}: downloading ...", flush=True)
            files = HfApi().list_repo_files(repo)
            skip = OTHER_WEIGHTS if any(f.endswith(".safetensors") for f in files) else None
            snapshot_download(repo, ignore_patterns=skip)
            print(f"{repo}: saving to Drive for next time ...", flush=True)
            with tarfile.open(local_tar, "w") as tar:
                tar.add(hub / folder, arcname=folder)
            save_to_drive(local_tar, archive)
        except Exception as exc:  # the server downloads whatever is missing when it starts
            print(f"WARNING: {repo} was not prepared ({exc}). The server will download it when needed.")
        finally:
            local_tar.unlink(missing_ok=True)
    print("Models are ready.")


def prepare_frames(src: Path, dest: Path, every: int, index_dir: Path | None) -> None:
    if not src.is_dir():
        raise SystemExit(f"Dataset folder not found: {src}")
    if index_dir is not None:
        meta = json.loads((index_dir / "index_meta.json").read_text(encoding="utf-8"))
        names = [entry["rel_path"] for entry in meta["entries"]]
        names = [name for name in names if (src / name).is_file()]
        if not names:
            raise SystemExit(f"None of the images in {index_dir} were found in {src}.")
    else:
        # Frame 1, 1 + every, ...: with a smaller step later, the frames indexed before are still included.
        names = [
            name for name in sorted(list_images(src))
            if Path(name).stem.isdigit() and (int(Path(name).stem) - 1) % every == 0
        ]
        if not names:
            raise SystemExit(f"No numbered frames found in {src}.")
    dest.mkdir(parents=True, exist_ok=True)
    for old in list(dest.rglob("*")):  # links of an earlier run; never real files
        if old.is_symlink():
            old.unlink()
    for name in names:
        link = dest / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to((src / name).resolve())
    videos = len({Path(name).parent for name in names})
    print(f"Ready: {len(names):,} frames from {videos} videos in {dest}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Speed up Colab sessions with copies kept on Google Drive.")
    commands = parser.add_subparsers(dest="command", required=True)
    images = commands.add_parser("images", help="put the image corpus on the local disk")
    images.add_argument("--src", type=Path, required=True, help="image folder on Drive")
    images.add_argument("--zip", type=Path, required=True, help="zip of those images on Drive (created if missing)")
    images.add_argument("--dest", type=Path, required=True, help="local folder to fill")
    models = commands.add_parser("models", help="restore or download Hugging Face models")
    models.add_argument("--cache-dir", type=Path, required=True, help="folder on Drive for the saved models")
    models.add_argument("repos", nargs="+", help="model names, e.g. google/embeddinggemma-2")
    frames = commands.add_parser("frames", help="link every Nth frame of a dataset with one folder per video")
    frames.add_argument("--src", type=Path, required=True, help="folder that holds one folder per video")
    frames.add_argument("--dest", type=Path, required=True, help="local folder for the links")
    frames.add_argument("--every", type=int, default=1, help="keep every Nth frame (default: all)")
    frames.add_argument("--index", type=Path, default=None, help="link exactly the frames in this index instead")
    args = parser.parse_args()
    if args.command == "images":
        prepare_images(args.src, args.zip, args.dest)
    elif args.command == "frames":
        prepare_frames(args.src, args.dest, max(1, args.every), args.index)
    else:
        prepare_models(args.cache_dir, args.repos)


if __name__ == "__main__":
    main()
