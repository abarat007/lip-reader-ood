"""Dataset with speaker-disjoint splits and on-the-fly video augmentation.

metadata.csv columns: clip_path, speaker_id, label, split   (clip_path relative to data/processed)
"""
import random
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

import config


def make_speaker_split(df, num_val=config.NUM_VAL_SPEAKERS, seed=config.SEED, val_speakers=None):
    """Assign split='train'/'val' by speaker. No speaker ever appears in both."""
    speakers = sorted(df.speaker_id.unique())
    if val_speakers is None:
        rng = random.Random(seed)
        val_speakers = rng.sample(speakers, num_val)
    df = df.copy()
    df["split"] = df.speaker_id.isin(val_speakers).map({True: "val", False: "train"})
    assert not set(df[df.split == "train"].speaker_id) & set(df[df.split == "val"].speaker_id)
    return df


def augment(x):
    """x: (1, T, H, W) normalised clip. Flip, frame drop/duplicate, brightness/contrast."""
    if random.random() < config.FLIP_P:
        x = x.flip(-1)
    if random.random() < config.FRAME_DROP_P:
        T = x.shape[1]
        idx = list(range(T))
        for _ in range(random.randint(1, 3)):
            i = random.randrange(len(idx))
            if random.random() < 0.5:
                idx.pop(i)                  # drop a frame
            else:
                idx.insert(i, idx[i])       # duplicate a frame
        idx = idx[:T] + [idx[-1]] * max(0, T - len(idx))
        x = x[:, idx]
    c = 1 + random.uniform(-config.CONTRAST, config.CONTRAST)
    b = random.uniform(-config.BRIGHTNESS, config.BRIGHTNESS)
    return x * c + b


class LipDataset(Dataset):
    def __init__(self, df, root=config.PROCESSED, train=False):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        x = torch.load(self.root / row.clip_path)
        if self.train:
            x = augment(x)
        return x, int(row.label)


def load_splits(csv=config.PROCESSED / "metadata.csv", **kw):
    df = make_speaker_split(pd.read_csv(csv), **kw)
    return (LipDataset(df[df.split == "train"], train=True),
            LipDataset(df[df.split == "val"], train=False), df)


if __name__ == "__main__":
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    rows = []
    for s in range(8):
        for lab in range(3):
            p = f"s{s}_{lab}.pt"
            torch.save(torch.randn(1, config.T, config.H, config.W), tmp / p)
            rows.append(dict(clip_path=p, speaker_id=f"s{s}", label=lab, split=""))
    df = make_speaker_split(pd.DataFrame(rows), num_val=2)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    assert not set(tr.speaker_id) & set(va.speaker_id) and len(va.speaker_id.unique()) == 2
    ds = LipDataset(tr, root=tmp, train=True)
    for _ in range(20):
        x, y = ds[0]
        assert x.shape == (1, config.T, config.H, config.W) and x.dtype == torch.float32
    print("train", len(tr), "val", len(va), "val speakers", sorted(va.speaker_id.unique()))
    print("OK")
