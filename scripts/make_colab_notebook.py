"""Writes notebooks/train_colab.ipynb (kept as code so the notebook stays easy to edit)."""
import json
from pathlib import Path

REPO = "https://github.com/abarat007/lip-reader-ood.git"
cells = [
    ("md", "# Lip reader: train on a Colab GPU\nRuntime > Change runtime type > **T4 GPU**, then Run all."),
    ("code", "!nvidia-smi -L\n!git clone -q " + REPO + " /content/lip-reader-ood || git -C /content/lip-reader-ood pull -q\n%cd /content/lip-reader-ood\n!pip -q install torch torchvision mediapipe opencv-python pandas scikit-learn tqdm matplotlib"),
    ("md", "## 1. Download GRID (speakers + word alignments)\nPick speakers; ~400 MB each. Speaker 21 does not exist in GRID."),
    ("code",
     "SPEAKERS = [f's{i}' for i in range(1, 21)]  # 20 speakers\n"
     "import os\n"
     "base = 'https://zenodo.org/records/3625687/files/'\n"
     "os.makedirs('data/raw_public', exist_ok=True)\n"
     "!cd data/raw_public && curl -sSLO {base}alignments.zip && unzip -q -o alignments.zip -d alignments\n"
     "for s in SPEAKERS:\n"
     "    !cd data/raw_public && curl -sSLO {base}{s}.zip && unzip -q -o {s}.zip -d {s} && rm {s}.zip"),
    ("md", "## 2. Cut digit clips and build metadata.csv"),
    ("code", "!python -m src.prepare_grid --speakers {' '.join(SPEAKERS)} --max_per_class 40"),
    ("md", "## 3. Train (speaker-disjoint validation)"),
    ("code", "!python -m src.train --workers 2"),
    ("md", "## 4. Save the checkpoint\nDownload it from the file pane (`checkpoints/best_model.pt`), or run the cell below."),
    ("code", "from google.colab import files\nfiles.download('checkpoints/best_model.pt')"),
]
nb = {"cells": [{"cell_type": "markdown" if k == "md" else "code", "metadata": {}, "source": s.splitlines(True),
                 **({} if k == "md" else {"outputs": [], "execution_count": None})} for k, s in cells],
      "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
Path("notebooks").mkdir(exist_ok=True)
Path("notebooks/train_colab.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote notebooks/train_colab.ipynb")
