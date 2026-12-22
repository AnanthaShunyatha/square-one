# Task 2 — Chess Bot

## Overview

`bot.py` exposes `get_move(fen: str) -> str`, returning a single legal move in standard UCI notation (e.g. `e2e4`, `e7e8q`, `e1g1`). The entire runtime bot is 100% pure Python + NumPy with zero compiled native libraries, zero subprocesses, and zero position-keyed lookup tables.

## Approach

### 1. Board & Move Generation
- **Bitboard + Mailbox (`FastBoard`)**: Pre-allocated flat undo arrays (zero tuple allocations on make/unmake) and incremental Zobrist keys used strictly for in-search move-path repetition detection (`rep_stack`).
- **Carry-Rippler Magic Bitboards & Precomputed Pin/Check Geometry**: Pure-geometry sliding-attack lookup tables (`R_TBL`, `B_TBL`, `BETWEEN_BB`, `LINE_BB`) initialized deterministically at import, plus per-node `slider_blockers` pin masks and enemy-king check masks to validate legality and `gives_check` in O(1) without redundant `is_attacked` calls.
- **Staged Move Generation**: Lazily generates captures/queen promotions (`gen_captures`) separately from quiet moves (`gen_quiets`) and validates PV/killer/countermove candidates via `is_pseudo_legal` before generating quiets.

### 2. Search (`_Searcher`)
- **Iterative Deepening + Aspiration Windows + PVS**: Searches within a strict `0.84 s` hard time budget (`0.69 s` soft cutoff, checked every 64 nodes) so every move completes comfortably under the `1.0 s` sandbox limit.
- **Move-Path Ordering Tree (`_PathNode`)**: Tracks best moves strictly along move edges (`move -> child`) for up to `ply <= 5` within the current `get_move` call and is discarded on return. Positions are never hashed, stored, or merged across transpositions.
- **Pruning & Extensions**: Check extensions and PV recapture / 7th-rank pawn push extensions (capped at 4), mate-distance pruning, Reverse Futility Pruning, Razoring, Null-Move Pruning, Late Move Pruning, Futility Pruning, Late Move Reductions (adjusted by PV, improving, history, and 1/2-ply continuation history), and Quiescence Search with delta pruning and O(1) pawn-short-circuited Static Exchange Evaluation (`see_ge`).
- **Move Ordering**: Move-path/PV move, SEE-positive captures (MVV-LVA + capture history `caphist`), promotions, 2 killer moves, countermove heuristic, quiet checks, 1-ply and 2-ply continuation history (`conthist`), gravity-updated `history[side][from][to]` with history/continuation malus, midgame piece-square deltas, and neural policy priors (`weights.npz`) at root and `ply == 1` (`depth >= 3`).

### 3. Evaluation (`weights.npz`)
- **DeepNNUE Evaluation**: Dual-perspective `(768 -> 512) x 2 -> 48 (ReLU) + skip -> 8` SCReLU NNUE (`clip(x, 0, 1)^2` via `np._core.umath.clip` and fused single-`np.dot` `(49 x 1024)` output projection) with 8 game-phase output buckets and `NNUE_SCALE = 1.00`, trained from scratch on unseen-game splits of `nnue_dataset_v6_quiet.npz` (`best val_wdl = 0.08343`, outperforming the flat `H=512` baseline `0.08666`).
- **Policy Prior**: Compact `(768 -> 32 -> 32 -> 4096)` neural move-ordering head bundled inside `weights.npz`, used strictly at `ply <= 1` (`depth >= 3` at `ply == 1`).
- **Lazy Incremental Accumulator**: Updates only when `evaluate()` is called, plus insufficient-material draw detection and endgame mop-up bonus.
- **Loading**: `weights.npz` (`2.4 MB`, `allow_pickle=False`) is loaded once at import using a path built from `__file__`.

## Training Data & Source
- **Source**: Challenge-provided `train.csv` game logs, filtered to quiet non-check positions (`ply >= 10`, best move not a capture/promotion/check, no forced mates) and labeled offline with Stockfish at 12,000 nodes per position (`nnue_dataset_v6_quiet.npz`, 1,000,000 positions, centipawn targets clipped to `±2500`).
- **Training**: Offline PyTorch training (`train_deep_nnue.py`) optimizing WDL MSE loss (`sigmoid(cp / 400)`), exported as `float32` arrays to `weights.npz`.

## External Code & Dependencies
- Runtime packages (`requirements.txt`): `python-chess` (FEN parsing and legality verification) and `numpy` (NNUE/policy tensor evaluation).
- No other runtime packages or external chess engines are used.

## Local & Docker Sandbox Verification
- **Docker `python:3.11-slim` (`--cpus=1 --memory=2g --network=none`)**:
  - Import time: `0.311 s` (limit: `20 s`), warm-up call: `0.811 s` (limit: `10 s`), peak RSS: `~41 MB` (limit: `2 GB`).
  - Search speed: `24.3k–30.6k nps` (`depth 5–7`), DeepNNUE eval parity: **PASS**.
  - Anchor gauntlet (`test_arena.py`, 12 games each, `0` faults, `MaxT = 0.852 s`):
    - vs `Random`: **12.0 / 12** (`+12 =0 -0`, `avg=0.702s max=0.845s`)
    - vs `Greedy`: **12.0 / 12** (`+12 =0 -0`, `avg=0.700s max=0.847s`)
    - vs `Minimax-2`: **12.0 / 12** (`+12 =0 -0`, `avg=0.714s max=0.846s`)
    - vs `Minimax-3`: **12.0 / 12** (`+12 =0 -0`, `avg=0.720s max=0.852s`)
- **Stockfish Gauntlet (`match_runner.py`, `0.15 s/move`, `0` faults, `MaxT <= 0.853 s`)**:
  - vs Stockfish `UCI_Elo 2200`: **12.5 / 20** (`+8 =9 -3`, `+88.7 ± 118.7` Elo vs 2200, LOS `94.5%`) and **5.0 / 12** (`+3 =4 -5` at `0.84s`; **17.5 / 32** combined)
  - vs Stockfish `UCI_Elo 2400`: **4.0 / 12** (`+2 =4 -6`, `-120.4 ± 186.4` Elo vs 2400)

## Rule Compliance
- **Pure Python + NumPy**: No compiled C/native shared objects, no `ctypes`.
- **No runtime engines**: Stockfish was used strictly offline for dataset labeling and local benchmarking.
- **No opening books, tablebases, or position-keyed tables**: Zero transposition tables or position-keyed caches anywhere.
- **No subprocesses, network access, or pickle**: Weights loaded via `numpy.load(..., allow_pickle=False)`.
- **Package size**: `2.5 MB` total (under the `50 MB` limit), containing strictly `bot.py`, `weights.npz`, `requirements.txt`, and `README.md`.
