# Lip-reader OOD: agent rules

Project spec: see PLAN.md. Goal: isolated-word lip reading (10 classes) that generalizes to unseen webcam video.

## Working loop (autonomous)
1. Pick the next unchecked item in PLAN.md (build order is fixed).
2. Make ONE small change (one function, one file, or one fix).
3. Verify it: run a quick sanity check or dummy-tensor test. Do not commit code that fails its check.
4. Commit and push right away with `scripts/commit.sh "message"`.
5. Tick the item in PLAN.md when its sanity check passes, then continue.

## Commit rules
- One logical change per commit. Push after every commit.
- Messages: plain English, present tense, under 72 chars, e.g. "add mouth crop to preprocess".
  No jargon, no prefixes needed, no trailing period.
- NEVER mention Claude, Anthropic, AI, or add Co-Authored-By / "Generated with" lines. A commit-msg hook enforces this.
- Identity stays Abhinav Barat <ab3299@cornell.edu>. Never change git config.
- Never commit data, videos, .pt files, or checkpoints (see .gitignore).
- No force-push, no history rewriting, no deleting branches without asking.

## Stop and ask the user when
- The task needs a decision not covered in PLAN.md (dataset format, class list, etc.).
- A check fails twice in a row for the same reason.
- An action is destructive or outside this repo.

## Code rules (from the spec)
- Train and OOD data go through the same src/preprocess.py. Output (1, 30, 64, 128) float32.
- Splits are always by speaker_id, never random.
- Model < 2M params. Input [B,1,30,64,128] -> [B,10].

## Environment and secrets
- Use uv only: `uv add <pkg>`, `uv run python -m src.train`, `uv sync`. No pip, no manual venvs.
- Keep `requirements.txt` in sync with `uv export --no-hashes -o requirements.txt` for Colab.
- Never commit API keys, tokens, kaggle.json, .env files, absolute home paths, or machine info.
  Read secrets from environment variables; document names in `.env.example` with empty values.
- Before every commit, check `git diff --cached` for anything that looks like a secret.
