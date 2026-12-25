"""Optional few-shot calibration: freeze the 3D CNN, tune the Bi-GRU + classifier on
k of my own clips per class, then test on the remaining OOD clips."""
import argparse
import random

import torch
import torch.nn as nn

import config
from src.dataset import augment
from src.evaluate_ood import load_model, load_ood, predict, report
from src.train import pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(config.CKPT_DIR / "best_model.pt"))
    ap.add_argument("--shots", type=int, default=1, help="own clips per class used to tune")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    random.seed(config.SEED); torch.manual_seed(config.SEED)
    device = pick_device()
    x, y, paths = load_ood()
    support, query = [], []
    for c in range(config.NUM_CLASSES):
        idx = [i for i in range(len(y)) if y[i] == c]
        random.shuffle(idx)
        support += idx[:args.shots]; query += idx[args.shots:]
    if not query:
        raise SystemExit("need more than --shots clips per class to leave a test set")
    print(f"tuning on {len(support)} clips, testing on {len(query)}")

    model = load_model(args.ckpt, device)
    before = report(predict(model, x[query], device), y[query], [paths[i] for i in query], tag="calib_before")
    for p in model.cnn.parameters():
        p.requires_grad = False
    tune = [p for n, p in model.named_parameters() if not n.startswith("cnn.")]
    opt = torch.optim.AdamW(tune, lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    xs, ys = x[support], y[support]
    for step in range(args.steps):
        model.train(); model.cnn.eval()      # keep BatchNorm statistics fixed
        xb = torch.stack([augment(c) for c in xs]).to(device)
        loss = loss_fn(model(xb), ys.to(device))
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    after = report(predict(model, x[query], device), y[query], [paths[i] for i in query], tag="calib_after")
    print(f"accuracy on held-out own clips: before {before:.3f} -> after {after:.3f}")
    torch.save({"model": model.state_dict()}, config.CKPT_DIR / "calibrated_model.pt")


if __name__ == "__main__":
    main()
