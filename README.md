# IITG.ai Square One - Chess Elo Prediction & Chess Bot

**Candidate Name:** Chitla Harshavardhan
**Roll Number:** 260102217
**Kaggle Team Name:** Anantha Shunyatha

---

## Task 1: Chess Elo Prediction

Predicts `white_elo` and `black_elo` for all 7,366 test games (14,732 predictions), evaluated by **MAE**.

- **5-Fold OOF CV MAE:** `152.54` (White) / `152.52` (Black) *(152.51 / 152.50 on T4 GPU)*
- **Kaggle Public LB MAE:** **`148.90399`**
- **Pipeline:** EDA & cleaning -> unified `python-chess` replay features -> multi-view phase-aware TF-IDF Ridge/Huber + OOF opening TE (seed `1337`) -> 5-fold PyTorch 1D-CNN + BiGRU + attention sequence model (seed `42`) -> 5-fold LightGBM + XGBoost + CatBoost MAE blend (seed `2026`).

## Task 2: Chess Bot Tournament (Bonus)

Pure Python + NumPy chess engine (`task2/bot.py`) exposing `get_move(fen: str) -> str` under the 1-CPU, 2 GB RAM, 1.0 s/move offline sandbox.

- **Architecture:** Magic-bitboard `FastBoard`, iterative-deepening PVS alpha-beta search with move-path ordering (zero position-keyed lookup tables), and a lazy dual-perspective `(768 -> 512)x2 -> 48 + skip -> 8` SCReLU DeepNNUE + compact policy prior bundled in `weights.npz` (`2.4 MB`, `allow_pickle=False`).
- **Docker Verification (`python:3.11-slim`, 1 CPU, 2 GB RAM, `--network=none`):** `0.311 s` import, `0.811 s` warm-up, `0.852 s` max move time, `0` faults, **48.0 / 48** vs Random/Greedy/Minimax-2/Minimax-3.

---

## Repository Structure

```text
.
|-- README.md
|-- task1/
|   |-- solution.ipynb      # Complete EDA, cleaning, feature engineering, NN + GBDT training
|   |-- submission.csv      # Final 14,732-row prediction file (id,elo)
|   `-- requirements.txt    # Python dependencies for Task 1
`-- task2/
    |-- bot.py              # get_move(fen) -> UCI move; loads weights.npz via __file__
    |-- weights.npz         # DeepNNUE + policy weights (no pickle)
    |-- requirements.txt    # Approved sandbox packages (python-chess, numpy)
    `-- README.md           # Detailed bot approach, training data, and benchmarks
```

---

## How to Reproduce (Task 1)

1. Install dependencies:
   ```bash
   pip install -r task1/requirements.txt
   ```
2. Place `train.csv`, `test.csv`, and `sample_submission.csv` inside `task1/data/`.
3. Open `task1/solution.ipynb` and run all cells top-to-bottom (`QUICK = True` for a fast 4,000-game smoke test; `QUICK = False` for the full 5-fold run generating `task1/submission.csv`).
