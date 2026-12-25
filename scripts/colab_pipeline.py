"""Download GRID and cut digit clips one speaker at a time, backing each one up.

Safe to rerun after a Colab reset: speakers already in the backup folder are restored, not redone.
Backups are stored as float16 to halve their size and restored as float32.
"""
import argparse
import random
import shutil
import subprocess
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import torch

import config
from src.prepare_grid import prepare_speaker

BASE_URL = "https://zenodo.org/records/3625687/files/"


def fetch(name, dest):
    """Download one zip from Zenodo, unzip it into dest, then delete the zip."""
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / name
    subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(zip_path), BASE_URL + name], check=True)
    subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(dest)], check=True)
    zip_path.unlink()


def cast_clips(folder, dtype):
    for p in folder.glob("*.pt"):
        torch.save(torch.load(p).to(dtype).clone(), p)


def run_speaker(spk, raw, out, backup, max_per_class):
    clip_dir = out / "grid" / spk
    archive = backup / f"{spk}.tar"
    if archive.exists():
        with tarfile.open(archive) as tar:
            tar.extractall(out / "grid", filter="data")
        cast_clips(clip_dir, torch.float32)
        return f"{spk} restored from backup"

    downloaded = not (raw / spk / spk).exists()
    if downloaded:
        fetch(f"{spk}.zip", raw / spk)
    rows = prepare_speaker(spk, raw, out, 3, max_per_class, random.Random(config.SEED))
    if not rows:
        raise RuntimeError(f"{spk} produced no clips")
    pd.DataFrame(rows).to_csv(clip_dir / "rows.csv", index=False)

    with tempfile.TemporaryDirectory() as tmp:
        small = Path(tmp) / spk
        shutil.copytree(clip_dir, small)
        cast_clips(small, torch.float16)
        local_tar = Path(tmp) / f"{spk}.tar"
        with tarfile.open(local_tar, "w") as tar:
            tar.add(small, arcname=spk)
        part = backup / f"{spk}.tar.part"
        shutil.copy(local_tar, part)
        part.rename(archive)  # only complete archives get the final name
    if downloaded:
        shutil.rmtree(raw / spk)
    return f"{spk} cut {len(rows)} clips and backed up"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", nargs="+", default=[f"s{i}" for i in range(1, 21)])
    ap.add_argument("--backup", required=True, help="folder that survives a reset, e.g. on Drive")
    ap.add_argument("--max_per_class", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--raw", default=str(config.RAW_PUBLIC))
    ap.add_argument("--out", default=str(config.PROCESSED))
    args = ap.parse_args()
    raw, out, backup = Path(args.raw), Path(args.out), Path(args.backup)
    backup.mkdir(parents=True, exist_ok=True)

    todo = [s for s in args.speakers if not (backup / f"{s}.tar").exists()]
    if todo and not (raw / "alignments" / "alignments").exists():
        fetch("alignments.zip", raw / "alignments")

    failed = []
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(run_speaker, s, raw, out, backup, args.max_per_class): s for s in args.speakers}
        for job in as_completed(jobs):
            try:
                print(job.result(), flush=True)
            except Exception as err:
                failed.append(jobs[job])
                print(f"FAILED {jobs[job]}: {err}", flush=True)
    if failed:
        raise SystemExit(f"failed speakers: {failed} (rerun to retry)")

    df = pd.concat([pd.read_csv(out / "grid" / s / "rows.csv") for s in args.speakers], ignore_index=True)
    df["split"] = ""
    df.to_csv(out / "metadata.csv", index=False)
    print("saved", out / "metadata.csv", len(df), "clips")


if __name__ == "__main__":
    main()
