# Autoresearch Program: Hidden Gem Radio Selection Quality (`selection-v1`)

> Immutable contract for Karpathy-style bounded Keep-on-Improvement Git Loop.
> Do NOT modify this file or `scripts/eval_selection_quality.py` after the initial commit.

## 1. Objective
Maximize `selection_score` (range `0.0000` to `1.0000`) measured deterministically offline by `scripts/eval_selection_quality.py`:

```text
selection_score =
    0.25 * noise_f1
  + 0.25 * ndcg5
  + 0.20 * routing_f1
  + 0.20 * diversity
  + 0.10 * credit_f1
```

Simultaneously, all **4 verification gates** must PASS and `holdout_score` must not regress below `baseline_holdout_score`.

## 2. File Scope Contract

### Editable Files (ONLY these 4 files may be modified during iterations)
- `src/recommender/bandit.py`
- `src/digger/pool.py`
- `src/adapters/youtube.py`
- `src/digger/history_importer.py`

### Immutable Files (STRICTLY FORBIDDEN to modify)
- `scripts/eval_selection_quality.py`
- `experiments/program.md`
- All existing files under `tests/`
- All other files outside Editable Files (except appending iteration rows to `experiments/selection_autoresearch.tsv`)

## 3. Stop Bounds
- **Maximum iterations**: `5` (`run_1` through `run_5`)
- **Early stop**: `3` consecutive `discard` (or `crash`) iterations

## 4. Verification Gates (All 4 Required)
1. `python3 scripts/eval_selection_quality.py` (offline, deterministic, <= 5s)
2. `python3 -m ruff check src tests`
3. `python3 -m pytest -q`
4. `bash -n scripts/start_android.sh`

## 5. Keep / Discard Decision Rule
- **KEEP (`git commit`)**:
  - `gates_ok == True`
  - `selection_score > best_score + 0.001`
  - `holdout_score >= baseline_holdout_score`
  - No immutable file modified and no out-of-scope file modified
  - Generalizable algorithmic/rule improvement (no test-case hardcoding or reward hacking)
- **DISCARD (`git checkout -- src/`)**:
  - Any condition above fails, or an error occurs (`crash`)
  - Revert all changes under `src/` immediately and record the failed hypothesis in `experiments/selection_autoresearch.tsv`

## 6. Ledger Format (`experiments/selection_autoresearch.tsv`)
Tab-separated columns:
```text
run_id	timestamp	commit	selection_score	holdout_score	delta	noise_f1	ndcg5	routing_f1	diversity	credit_f1	gates_ok	status	hypothesis
```
