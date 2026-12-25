"""Cut digit clips out of GRID sentences and write data/processed/grid + metadata.csv.

Layout expected (as unzipped from Zenodo record 3625687):
  data/raw_public/s1/s1/*.mpg   data/raw_public/alignments/alignments/s1/*.align
Align times are in 25 kHz samples, so frame = time / 1000 at 25 fps.
Sentence pattern: command colour preposition letter DIGIT adverb  -> the digit is word #5.
"""
import argparse
import random
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

import config
from src import preprocess

SAMPLES_PER_FRAME = 1000


def digit_span(align_path):
    words = [l.split() for l in Path(align_path).read_text().splitlines() if l.strip()]
    words = [w for w in words if w[2] != "sil"]
    if len(words) != 6 or words[4][2] not in config.CLASSES:
        return None
    s, e, w = words[4]
    return int(s) // SAMPLES_PER_FRAME, int(e) // SAMPLES_PER_FRAME + 1, w


def find_align_dir(vids, align_root):
    """Alignment folder numbers do not always match video folder numbers, so match by file name."""
    overlap = {d: len(vids.keys() & {p.stem for p in d.glob("*.align")})
               for d in sorted(align_root.iterdir()) if d.is_dir()}
    best = max(overlap, key=overlap.get, default=None)
    if best is None or overlap[best] == 0:
        raise FileNotFoundError(f"no alignment folder in {align_root} matches these videos")
    return best


def prepare_speaker(spk, raw, out_root, context, max_per_class, rng):
    vids = {p.stem: p for p in (raw / spk / spk).glob("*.mpg")}
    jobs = {c: [] for c in config.CLASSES}
    for al in find_align_dir(vids, raw / "alignments" / "alignments").glob("*.align"):
        span = digit_span(al)
        if span and al.stem in vids:
            jobs[span[2]].append((vids[al.stem], span))
    rows = []
    for cls, items in jobs.items():
        rng.shuffle(items)
        for vid, (s, e, w) in items[:max_per_class]:
            frames = preprocess.read_frames(vid)
            clip = frames[max(0, s - context): e + context]
            t = preprocess.process_frames(clip)
            if t is None:
                continue
            rel = Path("grid") / spk / f"{vid.stem}_{w}.pt"
            (out_root / rel).parent.mkdir(parents=True, exist_ok=True)
            torch.save(t, out_root / rel)
            rows.append(dict(clip_path=str(rel), speaker_id=spk,
                             label=config.CLASSES.index(w), split=""))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", nargs="+", required=True, help="e.g. s1 s2 s3")
    ap.add_argument("--max_per_class", type=int, default=40)
    ap.add_argument("--context", type=int, default=3, help="extra frames before/after the word")
    ap.add_argument("--raw", default=str(config.RAW_PUBLIC))
    args = ap.parse_args()

    rng = random.Random(config.SEED)
    csv = config.PROCESSED / "metadata.csv"
    old = pd.read_csv(csv) if csv.exists() else pd.DataFrame(
        columns=["clip_path", "speaker_id", "label", "split"])
    old = old[~old.speaker_id.isin(args.speakers)]
    rows = []
    for spk in tqdm(args.speakers):
        rows += prepare_speaker(spk, Path(args.raw), config.PROCESSED, args.context,
                                args.max_per_class, rng)
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(csv, index=False)
    print(df.groupby("speaker_id").size().to_string())
    print("saved", csv, len(df), "clips")


if __name__ == "__main__":
    main()
