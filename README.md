# IITG.ai Square One - Task 1: Chess Elo Prediction

**Candidate Name:** `Chitla Harshavardhan`\
**Roll Number:** `260102217`\
**Kaggle Team Name:** Anantha Shunyatha

---

## Overview

This repository contains the solution for **Task 1 (Chess Player Rating / Elo Prediction)** of the IITG.ai Square One recruitment challenge. Given raw online chess match logs (`train.csv` with 144,134 games and `test.csv` with 7,366 games), the objective is to predict both `white_elo` and `black_elo` for every test game, evaluated by **Mean Absolute Error (MAE)** across all 14,732 player predictions.

### Final Performance

* **5-Fold Out-of-Fold (OOF) CV MAE:** `152.54` (White) / `152.52` (Black) *(152.51 / 152.50 on T4 GPU)*
* **Kaggle Public Leaderboard MAE:** **`148.90399`**

---

## Solution Pipeline

1. **Exploratory Data Analysis & Data Cleaning**

   * Deduplicated 1,500 duplicate `game_id` entries.
   * Parsed mixed-type Elo columns, stripped provisional `?` suffixes (retaining provisional flags to down-weight noisy targets by `0.5` during training), and removed invalid outliers (`-1`, `9999`, `< 700`).
   * Normalized \~20 inconsistent `result` spellings into `1-0`, `0-1`, `draw`, and `unknown`, reconstructing missing results from checkmate (`#`) terminations.
   * Standardized `time_control` formats (extracting base time and increment) and recomputed true move/ply counts from `moves_san` to bypass corrupted `num_moves` entries.

2. **Domain Chess Feature Engineering (`python-chess`)**

   * Replayed every game ply-by-ply to extract per-side activity counts (captures, checks, castling ply, queen/king/pawn moves), material balance trajectories (at plies 20/40/60, lead changes, queen-trade ply), free-piece blunder counts, en-prise blunder proxies, piece-square table (PST) evaluation swings, mobility, king shield, bishop pair, doubled pawns, and resignation material deficits.

3. **Multi-View Move-Text Stacking (Disjoint Fold Seed `1337`)**

   * Modeled SAN and UCI move sequences with phase-aware (`o_`/`m_`/`e_`) and side-tagged tokens using TF-IDF n-grams + Ridge (`lsqr`), Huber SGD, and smoothed out-of-fold opening target encoding.

4. **PyTorch Sequence Neural Network (Disjoint Fold Seed `42`)**

   * Trained a 5-fold **Multi-Scale 1D-CNN + 2-Layer BiGRU + 4-Head Attention Pooling** network directly on factorized move sequences (`from_square`, `to_square`, `move_id`, piece, ply, and tactical flags) using L1 (MAE) loss.
   * Standalone 5-fold OOF MAE: `164.68`. Stacked OOF and test predictions (plus NN-vs-Ridge interaction features) into the tabular feature matrix (107 total features).

5. **Final GBDT Ensemble (Disjoint Fold Seed `2026`)**

   * Trained 5-fold **LightGBM**, **XGBoost**, and **CatBoost** models on MAE loss for `white_elo` and `black_elo`, with optimal blend weights fitted on unweighted OOF MAE and final predictions clipped to `[800, 1800]`.

---

## Repository Structure

```text
.
â”œâ”€â”€ README.md
â””â”€â”€ task1/
    â”œâ”€â”€ solution.ipynb       # Complete EDA, cleaning, feature engineering, NN + GBDT training
    â”œâ”€â”€ submission.csv       # Final 14,732-row prediction file (id,elo)
    â””â”€â”€ requirements.txt     # Python dependencies for Task 1
```

---

## How to Reproduce

1. **Install dependencies:**

   ```bash
   pip install -r task1/requirements.txt
   ```
2. **Add competition data:** Place `train.csv`, `test.csv`, and `sample_submission.csv` inside `task1/data/`.
3. **Run the notebook:** Open `task1/solution.ipynb` and run all cells top-to-bottom.
   * Set `QUICK = True` in the setup cell for a fast 4,000-game smoke test (`submission_quick.csv`).
   * Set `QUICK = False` for the full 5-fold run, which generates `task1/submission.csv` (intermediate feature caches are saved automatically).
