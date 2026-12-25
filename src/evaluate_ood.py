"""Zero-shot evaluation of the best checkpoint on my own clips (data/processed/ood/)."""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

import config
from src.model import LipReader
from src.train import pick_device


def load_ood(root=config.PROCESSED / "ood"):
    """Return (tensor [N,1,T,H,W], labels [N], paths)."""
    xs, ys, paths = [], [], []
    for i, cls in enumerate(config.CLASSES):
        for p in sorted((root / cls).glob("*.pt")):
            xs.append(torch.load(p)); ys.append(i); paths.append(str(p.relative_to(root)))
    if not xs:
        raise SystemExit(f"no processed clips in {root}; run `python -m src.prepare_ood` first")
    return torch.stack(xs), torch.tensor(ys), paths


def load_model(ckpt, device):
    m = LipReader().to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    return m.eval()


@torch.no_grad()
def predict(model, x, device, bs=16):
    return torch.cat([model(x[i:i + bs].to(device)).cpu() for i in range(0, len(x), bs)])


def report(logits, y, paths, tag="ood"):
    pred = logits.argmax(1)
    top2 = logits.topk(2, dim=1).indices
    acc = (pred == y).float().mean().item()
    acc2 = (top2 == y[:, None]).any(1).float().mean().item()
    print(f"overall accuracy {acc:.3f} | top-2 accuracy {acc2:.3f} | n={len(y)}")
    labels = list(range(config.NUM_CLASSES))
    print(classification_report(y, pred, labels=labels, target_names=config.CLASSES, zero_division=0))
    config.OUT_DIR.mkdir(exist_ok=True)
    cm = confusion_matrix(y, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels, config.CLASSES, rotation=45, ha="right")
    ax.set_yticks(labels, config.CLASSES)
    for i in labels:
        for j in labels:
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{tag} confusion matrix (acc {acc:.2f})")
    fig.tight_layout()
    fig.savefig(config.OUT_DIR / f"{tag}_confusion_matrix.png", dpi=150)
    plt.close(fig)
    with open(config.OUT_DIR / f"{tag}_misclassified.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["clip", "true", "predicted", "confidence"])
        probs = logits.softmax(1)
        for k in np.where((pred != y).numpy())[0]:
            w.writerow([paths[k], config.CLASSES[y[k]], config.CLASSES[pred[k]], f"{probs[k, pred[k]]:.3f}"])
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(config.CKPT_DIR / "best_model.pt"))
    args = ap.parse_args()
    device = pick_device()
    x, y, paths = load_ood()
    report(predict(load_model(args.ckpt, device), x, device), y, paths)
    print("saved", config.OUT_DIR / "ood_confusion_matrix.png")


if __name__ == "__main__":
    main()
