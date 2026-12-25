"""Train the lip reader. Speaker-disjoint validation, AdamW, cosine LR, early stopping."""
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from src.dataset import load_splits
from src.model import LipReader, count_params


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_epoch(model, loader, device, opt=None):
    train = opt is not None
    model.train(train)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    tot = correct = 0
    loss_sum = 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            tot += len(y)
    return loss_sum / tot, correct / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--val_speakers", nargs="*", default=None, help="hold these speakers out")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    random.seed(config.SEED); np.random.seed(config.SEED); torch.manual_seed(config.SEED)
    device = pick_device()
    train_ds, val_ds, df = load_splits(val_speakers=args.val_speakers)
    print("device", device, "| train", len(train_ds), "val", len(val_ds))
    print("val speakers:", sorted(df[df.split == "val"].speaker_id.unique()))

    tl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers,
                    drop_last=len(train_ds) > args.batch_size)
    vl = DataLoader(val_ds, args.batch_size, num_workers=args.workers)
    model = LipReader().to(device)
    print("params", count_params(model))
    opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    config.CKPT_DIR.mkdir(exist_ok=True)
    best, bad = 0.0, 0
    for ep in range(1, args.epochs + 1):
        trl, tra = run_epoch(model, tl, device, opt)
        val, vaa = run_epoch(model, vl, device)
        sched.step()
        print(f"ep {ep:02d} train loss {trl:.3f} acc {tra:.3f} | val loss {val:.3f} acc {vaa:.3f}")
        if vaa > best:
            best, bad = vaa, 0
            torch.save({"model": model.state_dict(), "val_acc": vaa, "epoch": ep},
                       config.CKPT_DIR / "best_model.pt")
        else:
            bad += 1
            if bad >= config.PATIENCE:
                print("early stop")
                break
    print(f"best val acc {best:.3f} -> {config.CKPT_DIR / 'best_model.pt'}")


if __name__ == "__main__":
    main()
