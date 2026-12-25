# lip-reader-ood

Isolated-word lip reading (10 classes: GRID digits zero..nine) built to work on **unseen** webcam video,
not just the speakers it was trained on.

How it generalizes: one shared preprocessing path for public and personal clips (MediaPipe face landmarks,
eye-line leveling, mouth crop scaled to mouth width, 30 frames, grayscale, per-clip normalization),
speaker-disjoint validation, a small 3D CNN + Bi-GRU (~0.6M parameters), and augmentation.

## Setup
```bash
uv sync
```
Colab: open `notebooks/train_colab.ipynb` (runtime: T4 GPU) and Run all.
`requirements.txt` is exported from uv for Colab: `uv export --no-hashes --no-dev -o requirements.txt`.

## Data (GRID, from Zenodo record 3625687)
Download `alignments.zip` and `sN.zip` for the speakers you want, unzip into `data/raw_public/`
(`data/raw_public/s1/s1/*.mpg`, `data/raw_public/alignments/alignments/s1/*.align`), then:
```bash
uv run python -m src.prepare_grid --speakers s1 s2 s3 --max_per_class 40
```
This cuts each spoken digit out of its sentence and writes `data/processed/metadata.csv`.

## Check mouth crops
```bash
uv run python -m src.preprocess some_clip.mp4 --debug_vis     # -> outputs/debug/*_mouth.mp4
uv run python -m scripts.test_preprocess some_face_or_video   # quick self-test
```

## Train
```bash
uv run python -m src.train                          # random held-out speakers
uv run python -m src.train --val_speakers s5 s9 s14 # choose them yourself
```
Best checkpoint: `checkpoints/best_model.pt`.

## Test on your own face
```bash
uv run python -m scripts.record_ood_helper --per_class 5   # records + trims to data/raw_ood/<class>/
uv run python -m src.prepare_ood --debug_vis               # same preprocessing as training
uv run python -m src.evaluate_ood                          # accuracy, top-2, confusion matrix
uv run python -m src.calibrate_ood --shots 1               # optional few-shot tuning of the GRU
```
Outputs go to `outputs/` (confusion matrix PNG, misclassified-clips CSV).

## Notes
- Splits are always by speaker, never random.
- Data, videos, tensors, checkpoints and secrets are gitignored.
