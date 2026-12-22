"""Task 2 Chess Bot (Pure Python + NumPy, zero position-keyed lookup tables).

Implements get_move(fen: str) -> str using:
- Bitboard + mailbox FastBoard with Carry-Rippler magic bitboards
- Lazy dual-perspective (768 -> 512)x2 -> 8 SCReLU NNUE evaluation (weights.npz)
- Iterative-deepening PVS alpha-beta search with staged move generation,
  move-path ordering tree (keyed strictly by move edges, zero position lookup),
  SEE pruning, Null-Move, RFP, Razoring, LMR, LMP, Futility, killers,
  countermoves, continuation history, and PST quiet ordering.
"""
import math
import os
import random
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import chess
import numpy as np

# Direct NumPy C ufunc bindings
_NP_MAX = np.maximum
_NP_MIN = np.minimum
_NP_CLIP = np._core.umath.clip if hasattr(np, "_core") else np.clip
_NP_MUL = np.multiply
_NP_ADD = np.add
_NP_SUB = np.subtract
_NP_DOT = np.dot
_NP_MATMUL = np.matmul
_NP_COPYTO = np.copyto

# =============================================================================
# CONFIGURATION
# =============================================================================
HARD_TIME_SEC = 0.84        # Safe hard stop under the 1.0s sandbox limit
SOFT_TIME_SEC = 0.69        # Do not start a new depth past this
TIME_BUDGET_SEC = HARD_TIME_SEC
NNUE_SCALE = 1.00           # Trained directly against Stockfish centipawns
MAX_DEPTH = 32
MAX_PLY = 64
MAX_QPLY = 10
MAX_STACK = 128
MAX_EXTENSIONS = 4
MATE_SCORE = 100_000
MATE_BOUND = 90_000
INF = 1_000_000

EMPTY = 0
WP, WN, WB, WR, WQ, WK = 1, 2, 3, 4, 5, 6
BP, BN, BB, BR, BQ, BK = 7, 8, 9, 10, 11, 12

FLAG_NORMAL = 0
FLAG_EP = 1
FLAG_CASTLE = 2
FLAG_DOUBLE = 3

FULL_64 = 0xFFFFFFFFFFFFFFFF
FILE_A = 0x0101010101010101
FILE_H = 0x8080808080808080
NOT_FILE_A = FULL_64 ^ FILE_A
NOT_FILE_H = FULL_64 ^ FILE_H
RANK_1 = 0x00000000000000FF
RANK_2 = 0x000000000000FF00
RANK_3 = 0x0000000000FF0000
RANK_6 = 0x0000FF0000000000
RANK_7 = 0x00FF000000000000
RANK_8 = 0xFF00000000000000
NOT_RANK_1 = FULL_64 ^ RANK_1
NOT_RANK_8 = FULL_64 ^ RANK_8

PHASE_W = (0, 0, 1, 1, 2, 4, 0, 0, 1, 1, 2, 4, 0)
SEE_VAL = (0, 100, 320, 330, 500, 900, 20000, 100, 320, 330, 500, 900, 20000)
FLIP_PIECE = (0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6)
PIECE_TYPE = (0, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6)

SQUARE_NAMES = tuple(
    "abcdefgh"[sq & 7] + "12345678"[sq >> 3] for sq in range(64)
)
PROMO_CHAR = ("", "", "n", "b", "r", "q", "", "", "n", "b", "r", "q", "")

# PeSTO midgame piece-square tables (used strictly for quiet move ordering)
_RAW_MG_PST = (
    (),
    (
          0,   0,   0,   0,   0,   0,   0,   0,
         98, 134,  61,  95,  68, 126,  34, -11,
         -6,   7,  26,  31,  65,  56,  25, -20,
        -14,  13,   6,  21,  23,  12,  17, -23,
        -27,  -2,  -5,  12,  17,   6,  10, -25,
        -26,  -4,  -4, -10,   3,   3,  33, -12,
        -35,  -1, -20, -23, -15,  24,  38, -22,
          0,   0,   0,   0,   0,   0,   0,   0,
    ),
    (
        -167, -89, -34, -49,  61, -97, -15, -107,
         -73, -41,  72,  36,  23,  62,   7,  -17,
         -47,  60,  37,  65,  84, 129,  73,   44,
          -9,  17,  19,  53,  37,  69,  18,   22,
         -13,   4,  16,  13,  28,  19,  21,   -8,
         -23,  -9,  12,  10,  19,  17,  25,  -16,
         -29, -53, -12,  -3,  -1,  18, -14,  -19,
        -105, -21, -58, -33, -17, -28, -19,  -23,
    ),
    (
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
         -4,   5,  19,  50,  37,  37,   7,  -2,
         -6,  13,  13,  26,  34,  12,  10,   4,
          0,  15,  15,  15,  14,  27,  18,  10,
          4,  15,  16,   0,   7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21,
    ),
    (
         32,  42,  32,  51,  63,   9,  31,  43,
         27,  32,  58,  62,  80,  67,  26,  44,
         -5,  19,  26,  36,  17,  45,  61,  16,
        -24, -11,   7,  26,  24,  35,  -8, -20,
        -36, -26, -12,  -1,   9,  -7,   6, -23,
        -45, -25, -16, -17,   3,   0,  -5, -33,
        -44, -16, -20,  -9,  -1,  11,  -6, -71,
        -19, -13,   1,  17,  16,   7, -37, -26,
    ),
    (
        -28,   0,  29,  12,  59,  44,  43,  45,
        -24, -39,  -5,   1, -16,  57,  28,  54,
        -13, -17,   7,   8,  29,  56,  47,  57,
        -27, -27, -16, -16,  -1,  17,  -2,   1,
         -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
         -1, -18,  -9,  10, -15, -25, -31, -50,
    ),
    (
        -65,  23,  16, -15, -56, -34,   2,  13,
         29,  -1, -20,  -7,  -8,  -4, -38, -29,
         -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
          1,   7,  -8, -64, -43, -16,   9,   8,
        -15,  36,  12, -54,   8, -28,  24,  14,
    ),
)

# Pure-geometry magic bitboard constants (square-indexed only; zero position tables)
R_MAGIC = (
    10412340205552926753, 162129874616606721, 144134293172546049, 9727789489451958304,
    72059827421188352, 144124040272151040, 4899925192886781456, 11673334641456187521,
    140772393369600, 434738376409612928, 563027833291328, 2533343526658056,
    140909287833728, 144678180980000868, 437975373335040002, 2814751948227617,
    4550328947130368, 565149589061888, 171137335864402560, 142387024234496,
    1155174404016121872, 3461157601851476992, 9224080123433715728, 9871892582225708033,
    27092037375435140, 23168914389213184, 1157425517088212992, 4613955412575125888,
    4785096079976448, 5334801832814575744, 2305847411571950080, 281565171307154,
    1152956963865231492, 4503874660474881, 35188750958640, 90151168130437120,
    152286760649360384, 10467491521971094016, 40815005561540626, 9302325846498875648,
    40673409082884101, 281655373856832, 292769161241755664, 4771564355223322664,
    1154073792859897984, 594757055286542344, 2455024781834190851, 70922799284228,
    1155227183854125312, 2342021614861813888, 5766894507488477312, 148619337593262208,
    2252126382199040, 567348033519744, 282608882684928, 281498766819584,
    74363271131463681, 144396740932436034, 144124121638305859, 144432947071549445,
    18577932848997378, 4612249294817742850, 9223398706471112724, 2344136817906979074,
)
R_SHIFT = (
    52, 53, 53, 53, 53, 53, 53, 52, 53, 54, 54, 54, 54, 54, 54, 53,
    53, 54, 54, 54, 54, 54, 54, 53, 53, 54, 54, 54, 54, 54, 54, 53,
    53, 54, 54, 54, 54, 54, 54, 53, 53, 54, 54, 54, 54, 54, 54, 53,
    53, 54, 54, 54, 54, 54, 54, 53, 52, 53, 53, 53, 53, 53, 53, 52,
)
R_MASK = (
    282578800148862, 565157600297596, 1130315200595066, 2260630401190006,
    4521260802379886, 9042521604759646, 18085043209519166, 36170086419038334,
    282578800180736, 565157600328704, 1130315200625152, 2260630401218048,
    4521260802403840, 9042521604775424, 18085043209518592, 36170086419037696,
    282578808340736, 565157608292864, 1130315208328192, 2260630408398848,
    4521260808540160, 9042521608822784, 18085043209388032, 36170086418907136,
    282580897300736, 565159647117824, 1130317180306432, 2260632246683648,
    4521262379438080, 9042522644946944, 18085043175964672, 36170086385483776,
    283115671060736, 565681586307584, 1130822006735872, 2261102847592448,
    4521664529305600, 9042787892731904, 18085034619584512, 36170077829103616,
    420017753620736, 699298018886144, 1260057572672512, 2381576680245248,
    4624614895390720, 9110691325681664, 18082844186263552, 36167887395782656,
    35466950888980736, 34905104758997504, 34344362452452352, 33222877839362048,
    30979908613181440, 26493970160820224, 17522093256097792, 35607136465616896,
    9079539427579068672, 8935706818303361536, 8792156787827803136, 8505056726876686336,
    7930856604974452736, 6782456361169985536, 4485655873561051136, 9115426935197958144,
)
B_MAGIC = (
    1243019962948386848, 10138219052204036, 2344143414538272772, 2537685755887872,
    565217701528576, 149671154565448, 1130405395693568, 36241037132305424,
    1425658593150016, 4611971908764829728, 4909504415486116932, 6954019636866204740,
    612490718644054528, 2393641646571520, 761112752269045760, 36030725595664544,
    297385066129295360, 565217767981188, 9077645443089024, 579838555140917664,
    844427350246661, 1688919670300736, 9224499287806183504, 4702110425994544128,
    2400493643329966112, 3460180685133726720, 2882462110552449536, 5629774479295042,
    2931988493498327043, 28236283268632578, 9225643640766923778, 14988685446558581760,
    4666872980941612040, 1148027598407232, 180425769443461122, 2305913687220912640,
    2395916102346606602, 4630265849382502529, 40534810428474560, 9293089994871309,
    91200229187011712, 7319603564781568, 150030561203782658, 586101408097378560,
    4702324397187334656, 7553108389868339460, 145333481726083584, 22696163194964032,
    6053262315508205576, 4612253692912210440, 289497374391537664, 346852303156,
    603484137332082688, 4803775160193536, 3459909114149274112, 290508570695434264,
    6919926242297316620, 11530341497887531264, 92606367927636032, 90114409654945792,
    4611686020038444032, 18155222453199106, 9800503569366450432, 2387057345080346640,
)
B_SHIFT = (
    58, 59, 59, 59, 59, 59, 59, 58, 59, 59, 59, 59, 59, 59, 59, 59,
    59, 59, 57, 57, 57, 57, 59, 59, 59, 59, 57, 55, 55, 57, 59, 59,
    59, 59, 57, 55, 55, 57, 59, 59, 59, 59, 57, 57, 57, 57, 59, 59,
    59, 59, 59, 59, 59, 59, 59, 59, 58, 59, 59, 59, 59, 59, 59, 58,
)
B_MASK = (
    18049651735527936, 70506452091904, 275415828992, 1075975168,
    38021120, 8657588224, 2216338399232, 567382630219776,
    9024825867763712, 18049651735527424, 70506452221952, 275449643008,
    9733406720, 2216342585344, 567382630203392, 1134765260406784,
    4512412933816832, 9024825867633664, 18049651768822272, 70515108615168,
    2491752130560, 567383701868544, 1134765256220672, 2269530512441344,
    2256206450263040, 4512412900526080, 9024834391117824, 18051867805491712,
    637888545440768, 1135039602493440, 2269529440784384, 4539058881568768,
    1128098963916800, 2256197927833600, 4514594912477184, 9592139778506752,
    19184279556981248, 2339762086609920, 4538784537380864, 9077569074761728,
    562958610993152, 1125917221986304, 2814792987328512, 5629586008178688,
    11259172008099840, 22518341868716544, 9007336962655232, 18014673925310464,
    2216338399232, 4432676798464, 11064376819712, 22137335185408,
    44272556441600, 87995357200384, 35253226045952, 70506452091904,
    567382630219776, 1134765260406784, 2832480465846272, 5667157807464448,
    11333774449049600, 22526811443298304, 9024825867763712, 18049651735527936,
)


# =============================================================================
# LOAD NNUE WEIGHTS ONCE AT IMPORT (Built from __file__, no pickle)
# =============================================================================
def _load_nnue():
    weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.npz")
    with np.load(weights_path, allow_pickle=False) as data:
        w1 = data["w1"].astype(np.float32, copy=False)
        b1 = data["b1"].astype(np.float32, copy=False)
        fc1_w = data["fc1_w"].astype(np.float32, copy=False)
        fc1_b = data["fc1_b"].astype(np.float32, copy=False)
        w2 = data["w2"].astype(np.float32, copy=False)
        skip_w = data["skip_w"].astype(np.float32, copy=False)
        b2 = data["b2"].astype(np.float32, copy=False)

    hidden = w1.shape[1]
    l2_dim = fc1_w.shape[0]
    n_buckets = w2.shape[0]

    w1_both = np.zeros((13 * 64, 2, hidden), dtype=np.float32)
    for p in range(1, 13):
        fp = FLIP_PIECE[p]
        w_base = (p - 1) * 64
        b_base = (fp - 1) * 64
        for sq in range(64):
            idx = (p << 6) | sq
            w1_both[idx, 0] = w1[w_base + sq]
            w1_both[idx, 1] = w1[b_base + (sq ^ 56)]
    w1_both = np.ascontiguousarray(w1_both)
    w1_rows = tuple(w1_both[i] for i in range(13 * 64))

    b1_both = np.ascontiguousarray(np.stack([b1, b1], axis=0), dtype=np.float32)

    fc1_w0 = fc1_w.astype(np.float32, copy=False)
    fc1_w1 = np.concatenate([fc1_w[:, hidden:], fc1_w[:, :hidden]], axis=1).astype(np.float32, copy=False)
    fc1_b_vec = np.ascontiguousarray(fc1_b, dtype=np.float32)

    w2_scaled = np.ascontiguousarray(w2 * NNUE_SCALE, dtype=np.float32)
    w2_tuple = tuple(w2_scaled[i] for i in range(n_buckets))

    skip_w0 = (skip_w * NNUE_SCALE).astype(np.float32, copy=False)
    skip_w1 = (np.concatenate([skip_w[:, hidden:], skip_w[:, :hidden]], axis=1) * NNUE_SCALE).astype(np.float32, copy=False)
    comb_side0 = tuple(np.ascontiguousarray(np.vstack([fc1_w0, skip_w0[i : i + 1]]), dtype=np.float32) for i in range(n_buckets))
    comb_side1 = tuple(np.ascontiguousarray(np.vstack([fc1_w1, skip_w1[i : i + 1]]), dtype=np.float32) for i in range(n_buckets))
    b2_tuple = tuple(float(b2[i] * NNUE_SCALE) for i in range(n_buckets))
    return (
        hidden, l2_dim, w1_both, w1_rows, b1_both,
        comb_side0, comb_side1, fc1_b_vec, w2_tuple, b2_tuple,
    )


(
    NNUE_HIDDEN, NNUE_L2, W1_BOTH, W1_ROWS, B1_BOTH,
    COMB_SIDE0, COMB_SIDE1, FC1_B, W2_TUPLE, B2_TUPLE,
) = _load_nnue()


def _load_policy():
    weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.npz")
    keys = ("policy_embedding", "policy_fc_w", "policy_fc_b", "policy_head_w", "policy_head_b")
    try:
        with np.load(weights_path, allow_pickle=False) as data:
            emb, fc_w, fc_b, head_w, head_b = (
                np.asarray(data[k], dtype=np.float32) for k in keys
            )
    except (OSError, KeyError, ValueError):
        return None
    # Pre-index policy embedding by (piece << 6) | sq for both sides
    emb_both = np.zeros((2, 13 * 64, emb.shape[1]), dtype=np.float32)
    for p in range(1, 13):
        fp = FLIP_PIECE[p]
        for sq in range(64):
            idx = (p << 6) | sq
            emb_both[0, idx] = emb[(p - 1) * 64 + sq]
            emb_both[1, idx] = emb[(fp - 1) * 64 + (sq ^ 56)]
    return np.ascontiguousarray(emb_both), np.ascontiguousarray(fc_w), np.ascontiguousarray(fc_b), np.ascontiguousarray(head_w), np.ascontiguousarray(head_b)


POLICY_DATA = _load_policy()


def _policy_move_scores(board: "FastBoard", moves: list[int]):
    if POLICY_DATA is None or not moves:
        return None
    emb_both, fc_w, fc_b, head_w, head_b = POLICY_DATA
    s = board.side
    emb_s = emb_both[s]
    b = board.b
    occ = board.occ[0] | board.occ[1]
    acc = np.zeros(emb_s.shape[1], dtype=np.float32)
    while occ:
        lsb = occ & -occ
        sq = lsb.bit_length() - 1
        acc += emb_s[(b[sq] << 6) | sq]
        occ ^= lsb
    hidden = _NP_MAX(fc_w @ acc + fc_b, 0.0)
    if s == 0:
        actions = [((m & 63) << 6) | ((m >> 6) & 63) for m in moves]
    else:
        actions = [(((m & 63) ^ 56) << 6) | (((m >> 6) & 63) ^ 56) for m in moves]
    return (head_w[actions] @ hidden + head_b[actions]).tolist()


# =============================================================================
# PRECOMPUTED PURE-GEOMETRY TABLES (Square-indexed only; zero position tables)
# =============================================================================
def _ray_att(sq: int, occ: int, dirs) -> int:
    att = 0
    r, f = sq >> 3, sq & 7
    for dr, df in dirs:
        rr, ff = r + dr, f + df
        while 0 <= rr < 8 and 0 <= ff < 8:
            b = 1 << ((rr << 3) | ff)
            att |= b
            if occ & b:
                break
            rr += dr
            ff += df
    return att


def _build_magic_table(magics, shifts, masks, dirs):
    tbl = []
    for sq in range(64):
        mask = masks[sq]
        magic = magics[sq]
        shift = shifts[sq]
        sub = [0] * (1 << (64 - shift))
        occ = 0
        while True:
            idx = ((occ * magic) & FULL_64) >> shift
            sub[idx] = _ray_att(sq, occ, dirs)
            occ = (occ - mask) & mask
            if occ == 0:
                break
        tbl.append(tuple(sub))
    return tuple(tbl)


def _init_tables():
    cmask = [15] * 64
    cmask[0] &= ~2
    cmask[4] &= ~3
    cmask[7] &= ~1
    cmask[56] &= ~8
    cmask[60] &= ~12
    cmask[63] &= ~4

    pawn_att_w = [0] * 64
    pawn_att_b = [0] * 64
    knight_bb = [0] * 64
    king_bb = [0] * 64
    diag_mask = [0] * 64
    orth_mask = [0] * 64
    center_dist = [0] * 64
    between_bb = [[0] * 64 for _ in range(64)]
    line_bb = [[0] * 64 for _ in range(64)]

    for sq in range(64):
        r, f = sq >> 3, sq & 7
        if r < 7:
            if f > 0:
                pawn_att_w[sq] |= 1 << (sq + 7)
            if f < 7:
                pawn_att_w[sq] |= 1 << (sq + 9)
        if r > 0:
            if f > 0:
                pawn_att_b[sq] |= 1 << (sq - 9)
            if f < 7:
                pawn_att_b[sq] |= 1 << (sq - 7)

        for dr, df in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
            nr, nf = r + dr, f + df
            if 0 <= nr < 8 and 0 <= nf < 8:
                knight_bb[sq] |= 1 << ((nr << 3) | nf)

        for dr in (-1, 0, 1):
            for df in (-1, 0, 1):
                if dr == 0 and df == 0:
                    continue
                nr, nf = r + dr, f + df
                if 0 <= nr < 8 and 0 <= nf < 8:
                    king_bb[sq] |= 1 << ((nr << 3) | nf)

        diag_mask[sq] = _ray_att(sq, 0, ((1, 1), (1, -1), (-1, 1), (-1, -1)))
        orth_mask[sq] = _ray_att(sq, 0, ((1, 0), (-1, 0), (0, 1), (0, -1)))
        center_dist[sq] = max(3 - f, f - 4) + max(3 - r, r - 4)

        for dr, df in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            full_line = (1 << sq) | _ray_att(sq, 0, ((dr, df), (-dr, -df)))
            rr, ff = r + dr, f + df
            line = 0
            while 0 <= rr < 8 and 0 <= ff < 8:
                sq2 = (rr << 3) | ff
                between_bb[sq][sq2] = line
                line_bb[sq][sq2] = full_line
                line |= 1 << sq2
                rr += dr
                ff += df

    king_dist = tuple(
        tuple(abs((a >> 3) - (b >> 3)) + abs((a & 7) - (b & 7)) for b in range(64))
        for a in range(64)
    )

    # PST oriented from the moving piece's perspective (positive = better square)
    pst = [(0,) * 64]
    for pt in range(1, 7):
        raw = _RAW_MG_PST[pt]
        pst.append(tuple(raw[sq ^ 56] for sq in range(64)))
    for pt in range(1, 7):
        raw = _RAW_MG_PST[pt]
        pst.append(tuple(raw[sq] for sq in range(64)))

    # Deterministic Zobrist keys used ONLY for in-search move-path repetition check
    rng = random.Random(20260405)
    z_psq = tuple(tuple(rng.getrandbits(64) for _ in range(64)) for _ in range(13))
    z_side = rng.getrandbits(64)
    z_castle = tuple(rng.getrandbits(64) for _ in range(16))
    z_ep = tuple(rng.getrandbits(64) for _ in range(8))

    lmr = tuple(
        tuple(
            0 if (d == 0 or m == 0) else int(0.5 + math.log(d) * math.log(m) / 2.0)
            for m in range(64)
        )
        for d in range(MAX_DEPTH + 1)
    )

    r_tbl = _build_magic_table(R_MAGIC, R_SHIFT, R_MASK, ((1, 0), (-1, 0), (0, 1), (0, -1)))
    b_tbl = _build_magic_table(B_MAGIC, B_SHIFT, B_MASK, ((1, 1), (1, -1), (-1, 1), (-1, -1)))

    return (
        tuple(cmask), tuple(pawn_att_w), tuple(pawn_att_b),
        tuple(knight_bb), tuple(king_bb), tuple(diag_mask), tuple(orth_mask),
        tuple(center_dist), king_dist,
        tuple(tuple(row) for row in between_bb),
        tuple(tuple(row) for row in line_bb),
        tuple(pst), z_psq, z_side, z_castle, z_ep, lmr, r_tbl, b_tbl,
    )


(
    CASTLE_MASK, PAWN_ATT_W, PAWN_ATT_B, KNIGHT_BB, KING_BB,
    DIAG_MASK, ORTH_MASK, CENTER_DIST, KING_DIST, BETWEEN_BB, LINE_BB,
    PST, Z_PSQ, Z_SIDE, Z_CASTLE, Z_EP, LMR_TABLE, R_TBL, B_TBL,
) = _init_tables()


def move_to_uci(move: int) -> str:
    return (
        SQUARE_NAMES[move & 63]
        + SQUARE_NAMES[(move >> 6) & 63]
        + PROMO_CHAR[(move >> 12) & 15]
    )


# =============================================================================
# FAST ZERO-ALLOCATION BOARD + MAGIC BITBOARDS + LAZY NNUE ACCUMULATOR
# =============================================================================
class FastBoard:
    __slots__ = (
        "b", "bb", "occ", "king_sq", "side", "castling", "ep",
        "halfmove", "phase", "key", "ply", "acc_valid",
        "acc", "acc_rows", "delta_stack", "_buf", "_buf_flat", "_comb_buf", "_l2_head",
        "u_cap", "u_c", "u_ep", "u_hm", "u_ph", "u_key", "rep_stack",
    )

    def __init__(self):
        self.b = [0] * 64
        self.bb = [0] * 13
        self.occ = [0, 0]
        self.king_sq = [4, 60]
        self.side = 0
        self.castling = 0
        self.ep = -1
        self.halfmove = 0
        self.phase = 0
        self.key = 0
        self.ply = 0
        self.acc_valid = 0
        self.acc = np.empty((MAX_STACK, 2, NNUE_HIDDEN), dtype=np.float32)
        self.acc_rows = tuple(self.acc[i] for i in range(MAX_STACK))
        self.delta_stack = [None] * MAX_STACK
        self._buf = np.empty((2, NNUE_HIDDEN), dtype=np.float32)
        self._buf_flat = self._buf.ravel()
        self._comb_buf = np.empty(NNUE_L2 + 1, dtype=np.float32)
        self._l2_head = self._comb_buf[:NNUE_L2]

        self.u_cap = [0] * MAX_STACK
        self.u_c = [0] * MAX_STACK
        self.u_ep = [0] * MAX_STACK
        self.u_hm = [0] * MAX_STACK
        self.u_ph = [0] * MAX_STACK
        self.u_key = [0] * MAX_STACK
        self.rep_stack = [0] * MAX_STACK

    @classmethod
    def from_chess_board(cls, py_board: chess.Board) -> "FastBoard":
        fb = cls()
        b = fb.b
        bb = fb.bb
        occ = fb.occ
        acc0 = fb.acc_rows[0]
        _NP_COPYTO(acc0, B1_BOTH)
        phase = 0
        key = 0

        for sq, piece in py_board.piece_map().items():
            p = piece.piece_type if piece.color == chess.WHITE else piece.piece_type + 6
            bit = 1 << sq
            b[sq] = p
            bb[p] |= bit
            occ[0 if p <= 6 else 1] |= bit
            if p == WK:
                fb.king_sq[0] = sq
            elif p == BK:
                fb.king_sq[1] = sq
            phase += PHASE_W[p]
            key ^= Z_PSQ[p][sq]
            _NP_ADD(acc0, W1_ROWS[(p << 6) | sq], out=acc0)

        fb.side = 0 if py_board.turn == chess.WHITE else 1
        if fb.side:
            key ^= Z_SIDE

        c = 0
        if py_board.has_kingside_castling_rights(chess.WHITE):
            c |= 1
        if py_board.has_queenside_castling_rights(chess.WHITE):
            c |= 2
        if py_board.has_kingside_castling_rights(chess.BLACK):
            c |= 4
        if py_board.has_queenside_castling_rights(chess.BLACK):
            c |= 8
        fb.castling = c
        key ^= Z_CASTLE[c]

        ep = py_board.ep_square
        if ep is not None and (
            (fb.side == 0 and (PAWN_ATT_B[ep] & bb[WP]))
            or (fb.side == 1 and (PAWN_ATT_W[ep] & bb[BP]))
        ):
            fb.ep = ep
            key ^= Z_EP[ep & 7]
        else:
            fb.ep = -1

        fb.halfmove = py_board.halfmove_clock
        fb.phase = phase
        fb.key = key
        fb.ply = 0
        fb.acc_valid = 0
        return fb

    def is_attacked(self, sq: int, by_side: int) -> bool:
        bb = self.bb
        if by_side == 0:
            if (PAWN_ATT_B[sq] & bb[WP]) or (KNIGHT_BB[sq] & bb[WN]) or (KING_BB[sq] & bb[WK]):
                return True
            diag = bb[WB] | bb[WQ]
            orth = bb[WR] | bb[WQ]
        else:
            if (PAWN_ATT_W[sq] & bb[BP]) or (KNIGHT_BB[sq] & bb[BN]) or (KING_BB[sq] & bb[BK]):
                return True
            diag = bb[BB] | bb[BQ]
            orth = bb[BR] | bb[BQ]

        all_occ = self.occ[0] | self.occ[1]
        if DIAG_MASK[sq] & diag:
            if B_TBL[sq][(((all_occ & B_MASK[sq]) * B_MAGIC[sq]) & FULL_64) >> B_SHIFT[sq]] & diag:
                return True
        if ORTH_MASK[sq] & orth:
            if R_TBL[sq][(((all_occ & R_MASK[sq]) * R_MAGIC[sq]) & FULL_64) >> R_SHIFT[sq]] & orth:
                return True
        return False

    def slider_blockers(self, ksq: int, sniper_side: int) -> int:
        bb = self.bb
        if sniper_side == 0:
            snipers = (DIAG_MASK[ksq] & (bb[WB] | bb[WQ])) | (ORTH_MASK[ksq] & (bb[WR] | bb[WQ]))
        else:
            snipers = (DIAG_MASK[ksq] & (bb[BB] | bb[BQ])) | (ORTH_MASK[ksq] & (bb[BR] | bb[BQ]))
        if not snipers:
            return 0
        all_occ = self.occ[0] | self.occ[1]
        btw_row = BETWEEN_BB[ksq]
        blockers = 0
        while snipers:
            lsb = snipers & -snipers
            btw = btw_row[lsb.bit_length() - 1] & all_occ
            if btw and (btw & (btw - 1)) == 0:
                blockers |= btw
            snipers ^= lsb
        return blockers

    def is_pseudo_legal(self, move: int) -> bool:
        f = move & 63
        p = self.b[f]
        if p == 0:
            return False
        s = self.side
        if (p <= 6) != (s == 0):
            return False
        t = (move >> 6) & 63
        target = self.b[t]
        if target and (target <= 6) == (s == 0):
            return False
        promo = (move >> 12) & 15
        flag = move >> 16
        if promo and (p != (WP if s == 0 else BP)):
            return False

        pt = p if s == 0 else p - 6
        all_occ = self.occ[0] | self.occ[1]

        if flag == FLAG_CASTLE:
            if pt != 6 or target:
                return False
            c = self.castling
            if s == 0:
                if f != 4:
                    return False
                if t == 6:
                    return bool(c & 1) and (all_occ & 0x60) == 0 and not self.is_attacked(4, 1) and not self.is_attacked(5, 1) and not self.is_attacked(6, 1)
                if t == 2:
                    return bool(c & 2) and (all_occ & 0x0E) == 0 and not self.is_attacked(4, 1) and not self.is_attacked(3, 1) and not self.is_attacked(2, 1)
                return False
            else:
                if f != 60:
                    return False
                if t == 62:
                    return bool(c & 4) and (all_occ & (0x60 << 56)) == 0 and not self.is_attacked(60, 0) and not self.is_attacked(61, 0) and not self.is_attacked(62, 0)
                if t == 58:
                    return bool(c & 8) and (all_occ & (0x0E << 56)) == 0 and not self.is_attacked(60, 0) and not self.is_attacked(59, 0) and not self.is_attacked(58, 0)
                return False

        if flag == FLAG_EP:
            if pt != 1 or t != self.ep or target != 0:
                return False
            if s == 0:
                return bool(PAWN_ATT_W[f] & (1 << t)) and self.b[t - 8] == BP
            return bool(PAWN_ATT_B[f] & (1 << t)) and self.b[t + 8] == WP

        if pt == 1:
            t_bit = 1 << t
            if s == 0:
                if promo:
                    if (f >> 3) != 6 or promo < WN or promo > WQ:
                        return False
                elif (f >> 3) == 6:
                    return False
                if flag == FLAG_DOUBLE:
                    return (f >> 3) == 1 and t == f + 16 and target == 0 and self.b[f + 8] == 0
                if t == f + 8:
                    return target == 0
                return bool(PAWN_ATT_W[f] & t_bit) and target != 0
            else:
                if promo:
                    if (f >> 3) != 1 or promo < BN or promo > BQ:
                        return False
                elif (f >> 3) == 1:
                    return False
                if flag == FLAG_DOUBLE:
                    return (f >> 3) == 6 and t == f - 16 and target == 0 and self.b[f - 8] == 0
                if t == f - 8:
                    return target == 0
                return bool(PAWN_ATT_B[f] & t_bit) and target != 0

        if pt == 2:
            return bool(KNIGHT_BB[f] & (1 << t))
        if pt == 3:
            return bool(DIAG_MASK[f] & (1 << t)) and not (BETWEEN_BB[f][t] & all_occ)
        if pt == 4:
            return bool(ORTH_MASK[f] & (1 << t)) and not (BETWEEN_BB[f][t] & all_occ)
        if pt == 5:
            return bool((DIAG_MASK[f] | ORTH_MASK[f]) & (1 << t)) and not (BETWEEN_BB[f][t] & all_occ)
        return bool(KING_BB[f] & (1 << t))

    def make_move(self, move: int):
        f = move & 63
        t = (move >> 6) & 63
        promo = (move >> 12) & 15
        flag = move >> 16

        s = self.side
        opp = s ^ 1
        b = self.b
        bb = self.bb
        occ = self.occ
        ply = self.ply

        p = b[f]
        cap = b[t]
        old_c = self.castling
        old_ep = self.ep
        phase = self.phase
        key = self.key

        self.u_cap[ply] = cap
        self.u_c[ply] = old_c
        self.u_ep[ply] = old_ep
        self.u_hm[ply] = self.halfmove
        self.u_ph[ply] = phase
        self.u_key[ply] = key
        self.rep_stack[ply] = key

        if old_ep != -1:
            key ^= Z_EP[old_ep & 7]
            self.ep = -1

        self.halfmove = 0 if (cap or p == WP or p == BP) else self.halfmove + 1

        f_bit = 1 << f
        t_bit = 1 << t
        ft_bit = f_bit | t_bit
        sub1 = (p << 6) | f
        sub2 = -1
        add2 = -1

        if cap:
            bb[cap] ^= t_bit
            occ[opp] ^= t_bit
            phase -= PHASE_W[cap]
            key ^= Z_PSQ[cap][t]
            sub2 = (cap << 6) | t

        new_p = promo if promo else p
        b[f] = 0
        b[t] = new_p
        bb[p] ^= f_bit
        bb[new_p] ^= t_bit
        occ[s] ^= ft_bit
        key ^= Z_PSQ[p][f] ^ Z_PSQ[new_p][t]
        add1 = (new_p << 6) | t

        if promo:
            phase += PHASE_W[new_p]
        elif p == WK:
            self.king_sq[0] = t
        elif p == BK:
            self.king_sq[1] = t

        if flag == FLAG_EP:
            cap_sq = t - 8 if s == 0 else t + 8
            cap_p = BP if s == 0 else WP
            cap_bit = 1 << cap_sq
            b[cap_sq] = 0
            bb[cap_p] ^= cap_bit
            occ[opp] ^= cap_bit
            key ^= Z_PSQ[cap_p][cap_sq]
            sub2 = (cap_p << 6) | cap_sq
        elif flag == FLAG_CASTLE:
            if t == 6:
                rf, rt, rp = 7, 5, WR
            elif t == 2:
                rf, rt, rp = 0, 3, WR
            elif t == 62:
                rf, rt, rp = 63, 61, BR
            else:
                rf, rt, rp = 56, 59, BR
            r_ft = (1 << rf) | (1 << rt)
            b[rf] = 0
            b[rt] = rp
            bb[rp] ^= r_ft
            occ[s] ^= r_ft
            key ^= Z_PSQ[rp][rf] ^ Z_PSQ[rp][rt]
            sub2 = (rp << 6) | rf
            add2 = (rp << 6) | rt
        elif flag == FLAG_DOUBLE:
            ep_sq = (f + t) >> 1
            if (opp == 0 and (PAWN_ATT_B[ep_sq] & bb[WP])) or (
                opp == 1 and (PAWN_ATT_W[ep_sq] & bb[BP])
            ):
                self.ep = ep_sq
                key ^= Z_EP[ep_sq & 7]

        new_c = old_c & CASTLE_MASK[f] & CASTLE_MASK[t]
        if new_c != old_c:
            self.castling = new_c
            key ^= Z_CASTLE[old_c] ^ Z_CASTLE[new_c]

        self.delta_stack[ply] = (sub1, add1, sub2, add2)
        self.ply = ply + 1
        self.side = opp
        self.phase = phase
        self.key = key ^ Z_SIDE

    def unmake_move(self, move: int):
        self.side ^= 1
        s = self.side
        opp = s ^ 1
        ply = self.ply - 1
        self.ply = ply
        if self.acc_valid > ply:
            self.acc_valid = ply

        cap = self.u_cap[ply]
        self.castling = self.u_c[ply]
        self.ep = self.u_ep[ply]
        self.halfmove = self.u_hm[ply]
        self.phase = self.u_ph[ply]
        self.key = self.u_key[ply]

        f = move & 63
        t = (move >> 6) & 63
        promo = (move >> 12) & 15
        flag = move >> 16

        b = self.b
        bb = self.bb
        occ = self.occ
        f_bit = 1 << f
        t_bit = 1 << t
        ft_bit = f_bit | t_bit

        if promo:
            p = WP if s == 0 else BP
            b[f] = p
            b[t] = cap
            bb[promo] ^= t_bit
            bb[p] ^= f_bit
            occ[s] ^= ft_bit
        else:
            p = b[t]
            b[f] = p
            b[t] = cap
            bb[p] ^= ft_bit
            occ[s] ^= ft_bit
            if p == WK:
                self.king_sq[0] = f
            elif p == BK:
                self.king_sq[1] = f

        if cap:
            bb[cap] ^= t_bit
            occ[opp] ^= t_bit

        if flag == FLAG_EP:
            cap_sq = t - 8 if s == 0 else t + 8
            cap_p = BP if s == 0 else WP
            cap_bit = 1 << cap_sq
            b[cap_sq] = cap_p
            bb[cap_p] ^= cap_bit
            occ[opp] ^= cap_bit
        elif flag == FLAG_CASTLE:
            if t == 6:
                rf, rt, rp = 7, 5, WR
            elif t == 2:
                rf, rt, rp = 0, 3, WR
            elif t == 62:
                rf, rt, rp = 63, 61, BR
            else:
                rf, rt, rp = 56, 59, BR
            r_ft = (1 << rf) | (1 << rt)
            b[rt] = 0
            b[rf] = rp
            bb[rp] ^= r_ft
            occ[s] ^= r_ft

    def make_null(self):
        ply = self.ply
        self.u_cap[ply] = 0
        self.u_c[ply] = self.castling
        self.u_ep[ply] = self.ep
        self.u_hm[ply] = self.halfmove
        self.u_ph[ply] = self.phase
        self.u_key[ply] = self.key
        self.rep_stack[ply] = -1
        self.delta_stack[ply] = None
        self.ply = ply + 1
        if self.ep != -1:
            self.key ^= Z_EP[self.ep & 7]
            self.ep = -1
        self.side ^= 1
        self.key ^= Z_SIDE

    def unmake_null(self):
        self.side ^= 1
        ply = self.ply - 1
        self.ply = ply
        if self.acc_valid > ply:
            self.acc_valid = ply
        self.castling = self.u_c[ply]
        self.ep = self.u_ep[ply]
        self.halfmove = self.u_hm[ply]
        self.phase = self.u_ph[ply]
        self.key = self.u_key[ply]

    # -------------------------------------------------------------------------
    # MAGIC-BITBOARD MOVE GENERATION (ALL, CAPTURES+QPROMOS, QUIETS+UNDERPROMOS)
    # -------------------------------------------------------------------------
    def gen_moves(self, in_check: bool) -> list[int]:
        moves = []
        append = moves.append
        bb = self.bb
        s = self.side
        opp = s ^ 1
        own_occ = self.occ[s]
        opp_occ = self.occ[opp]
        all_occ = own_occ | opp_occ
        empty = (~all_occ) & FULL_64
        not_own = (~own_occ) & FULL_64
        ep = self.ep

        if s == 0:
            wp = bb[WP]
            c = ((wp & NOT_FILE_A) << 7) & opp_occ
            m = c & NOT_RANK_8
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t - 7) | (t << 6))
                m ^= lsb
            m = c & RANK_8
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                base = (t - 7) | (t << 6)
                append(base | (WQ << 12))
                append(base | (WR << 12))
                append(base | (WB << 12))
                append(base | (WN << 12))
                m ^= lsb

            c = ((wp & NOT_FILE_H) << 9) & opp_occ
            m = c & NOT_RANK_8
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t - 9) | (t << 6))
                m ^= lsb
            m = c & RANK_8
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                base = (t - 9) | (t << 6)
                append(base | (WQ << 12))
                append(base | (WR << 12))
                append(base | (WB << 12))
                append(base | (WN << 12))
                m ^= lsb

            if ep != -1:
                epa = PAWN_ATT_B[ep] & wp
                while epa:
                    lsb = epa & -epa
                    append((lsb.bit_length() - 1) | (ep << 6) | (FLAG_EP << 16))
                    epa ^= lsb

            p1 = (wp << 8) & empty
            m = p1 & RANK_8
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                base = (t - 8) | (t << 6)
                append(base | (WQ << 12))
                append(base | (WR << 12))
                append(base | (WB << 12))
                append(base | (WN << 12))
                m ^= lsb
            m = p1 & NOT_RANK_8
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t - 8) | (t << 6))
                m ^= lsb
            p2 = ((p1 & RANK_3) << 8) & empty
            while p2:
                lsb = p2 & -p2
                t = lsb.bit_length() - 1
                append((t - 16) | (t << 6) | (FLAG_DOUBLE << 16))
                p2 ^= lsb

            knights, bishops, rooks, queens = bb[WN], bb[WB], bb[WR], bb[WQ]
            ksq = self.king_sq[0]
        else:
            bp = bb[BP]
            c = ((bp & NOT_FILE_H) >> 7) & opp_occ
            m = c & NOT_RANK_1
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t + 7) | (t << 6))
                m ^= lsb
            m = c & RANK_1
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                base = (t + 7) | (t << 6)
                append(base | (BQ << 12))
                append(base | (BR << 12))
                append(base | (BB << 12))
                append(base | (BN << 12))
                m ^= lsb

            c = ((bp & NOT_FILE_A) >> 9) & opp_occ
            m = c & NOT_RANK_1
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t + 9) | (t << 6))
                m ^= lsb
            m = c & RANK_1
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                base = (t + 9) | (t << 6)
                append(base | (BQ << 12))
                append(base | (BR << 12))
                append(base | (BB << 12))
                append(base | (BN << 12))
                m ^= lsb

            if ep != -1:
                epa = PAWN_ATT_W[ep] & bp
                while epa:
                    lsb = epa & -epa
                    append((lsb.bit_length() - 1) | (ep << 6) | (FLAG_EP << 16))
                    epa ^= lsb

            p1 = (bp >> 8) & empty
            m = p1 & RANK_1
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                base = (t + 8) | (t << 6)
                append(base | (BQ << 12))
                append(base | (BR << 12))
                append(base | (BB << 12))
                append(base | (BN << 12))
                m ^= lsb
            m = p1 & NOT_RANK_1
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t + 8) | (t << 6))
                m ^= lsb
            p2 = ((p1 & RANK_6) >> 8) & empty
            while p2:
                lsb = p2 & -p2
                t = lsb.bit_length() - 1
                append((t + 16) | (t << 6) | (FLAG_DOUBLE << 16))
                p2 ^= lsb

            knights, bishops, rooks, queens = bb[BN], bb[BB], bb[BR], bb[BQ]
            ksq = self.king_sq[1]

        while knights:
            lsb = knights & -knights
            f = lsb.bit_length() - 1
            att = KNIGHT_BB[f] & not_own
            while att:
                tl = att & -att
                append(f | ((tl.bit_length() - 1) << 6))
                att ^= tl
            knights ^= lsb

        btbl, bmsk, bmg, bsh = B_TBL, B_MASK, B_MAGIC, B_SHIFT
        while bishops:
            lsb = bishops & -bishops
            f = lsb.bit_length() - 1
            att = btbl[f][(((all_occ & bmsk[f]) * bmg[f]) & FULL_64) >> bsh[f]] & not_own
            while att:
                tl = att & -att
                append(f | ((tl.bit_length() - 1) << 6))
                att ^= tl
            bishops ^= lsb

        rtbl, rmsk, rmg, rsh = R_TBL, R_MASK, R_MAGIC, R_SHIFT
        while rooks:
            lsb = rooks & -rooks
            f = lsb.bit_length() - 1
            att = rtbl[f][(((all_occ & rmsk[f]) * rmg[f]) & FULL_64) >> rsh[f]] & not_own
            while att:
                tl = att & -att
                append(f | ((tl.bit_length() - 1) << 6))
                att ^= tl
            rooks ^= lsb

        while queens:
            lsb = queens & -queens
            f = lsb.bit_length() - 1
            att = (
                btbl[f][(((all_occ & bmsk[f]) * bmg[f]) & FULL_64) >> bsh[f]]
                | rtbl[f][(((all_occ & rmsk[f]) * rmg[f]) & FULL_64) >> rsh[f]]
            ) & not_own
            while att:
                tl = att & -att
                append(f | ((tl.bit_length() - 1) << 6))
                att ^= tl
            queens ^= lsb

        att = KING_BB[ksq] & not_own
        while att:
            tl = att & -att
            append(ksq | ((tl.bit_length() - 1) << 6))
            att ^= tl

        if not in_check:
            c = self.castling
            if s == 0:
                if (c & 1) and (all_occ & 0x60) == 0:
                    if not self.is_attacked(5, 1) and not self.is_attacked(6, 1):
                        append(4 | (6 << 6) | (FLAG_CASTLE << 16))
                if (c & 2) and (all_occ & 0x0E) == 0:
                    if not self.is_attacked(3, 1) and not self.is_attacked(2, 1):
                        append(4 | (2 << 6) | (FLAG_CASTLE << 16))
            else:
                if (c & 4) and (all_occ & (0x60 << 56)) == 0:
                    if not self.is_attacked(61, 0) and not self.is_attacked(62, 0):
                        append(60 | (62 << 6) | (FLAG_CASTLE << 16))
                if (c & 8) and (all_occ & (0x0E << 56)) == 0:
                    if not self.is_attacked(59, 0) and not self.is_attacked(58, 0):
                        append(60 | (58 << 6) | (FLAG_CASTLE << 16))

        return moves

    def gen_captures(self) -> list[int]:
        moves = []
        append = moves.append
        bb = self.bb
        s = self.side
        opp_occ = self.occ[s ^ 1]
        all_occ = self.occ[s] | opp_occ
        empty = (~all_occ) & FULL_64
        ep = self.ep

        if s == 0:
            wp = bb[WP]
            c = ((wp & NOT_FILE_A) << 7) & opp_occ
            m = c & NOT_RANK_8
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t - 7) | (t << 6))
                m ^= lsb
            m = c & RANK_8
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t - 7) | (t << 6) | (WQ << 12))
                m ^= lsb

            c = ((wp & NOT_FILE_H) << 9) & opp_occ
            m = c & NOT_RANK_8
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t - 9) | (t << 6))
                m ^= lsb
            m = c & RANK_8
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t - 9) | (t << 6) | (WQ << 12))
                m ^= lsb

            m = ((wp & RANK_7) << 8) & empty
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t - 8) | (t << 6) | (WQ << 12))
                m ^= lsb

            if ep != -1:
                epa = PAWN_ATT_B[ep] & wp
                while epa:
                    lsb = epa & -epa
                    append((lsb.bit_length() - 1) | (ep << 6) | (FLAG_EP << 16))
                    epa ^= lsb

            knights, bishops, rooks, queens = bb[WN], bb[WB], bb[WR], bb[WQ]
            ksq = self.king_sq[0]
        else:
            bp = bb[BP]
            c = ((bp & NOT_FILE_H) >> 7) & opp_occ
            m = c & NOT_RANK_1
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t + 7) | (t << 6))
                m ^= lsb
            m = c & RANK_1
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t + 7) | (t << 6) | (BQ << 12))
                m ^= lsb

            c = ((bp & NOT_FILE_A) >> 9) & opp_occ
            m = c & NOT_RANK_1
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t + 9) | (t << 6))
                m ^= lsb
            m = c & RANK_1
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t + 9) | (t << 6) | (BQ << 12))
                m ^= lsb

            m = ((bp & RANK_2) >> 8) & empty
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t + 8) | (t << 6) | (BQ << 12))
                m ^= lsb

            if ep != -1:
                epa = PAWN_ATT_W[ep] & bp
                while epa:
                    lsb = epa & -epa
                    append((lsb.bit_length() - 1) | (ep << 6) | (FLAG_EP << 16))
                    epa ^= lsb

            knights, bishops, rooks, queens = bb[BN], bb[BB], bb[BR], bb[BQ]
            ksq = self.king_sq[1]

        while knights:
            lsb = knights & -knights
            f = lsb.bit_length() - 1
            att = KNIGHT_BB[f] & opp_occ
            while att:
                tl = att & -att
                append(f | ((tl.bit_length() - 1) << 6))
                att ^= tl
            knights ^= lsb

        btbl, bmsk, bmg, bsh = B_TBL, B_MASK, B_MAGIC, B_SHIFT
        while bishops:
            lsb = bishops & -bishops
            f = lsb.bit_length() - 1
            if DIAG_MASK[f] & opp_occ:
                att = btbl[f][(((all_occ & bmsk[f]) * bmg[f]) & FULL_64) >> bsh[f]] & opp_occ
                while att:
                    tl = att & -att
                    append(f | ((tl.bit_length() - 1) << 6))
                    att ^= tl
            bishops ^= lsb

        rtbl, rmsk, rmg, rsh = R_TBL, R_MASK, R_MAGIC, R_SHIFT
        while rooks:
            lsb = rooks & -rooks
            f = lsb.bit_length() - 1
            if ORTH_MASK[f] & opp_occ:
                att = rtbl[f][(((all_occ & rmsk[f]) * rmg[f]) & FULL_64) >> rsh[f]] & opp_occ
                while att:
                    tl = att & -att
                    append(f | ((tl.bit_length() - 1) << 6))
                    att ^= tl
            rooks ^= lsb

        while queens:
            lsb = queens & -queens
            f = lsb.bit_length() - 1
            att = 0
            if DIAG_MASK[f] & opp_occ:
                att |= btbl[f][(((all_occ & bmsk[f]) * bmg[f]) & FULL_64) >> bsh[f]]
            if ORTH_MASK[f] & opp_occ:
                att |= rtbl[f][(((all_occ & rmsk[f]) * rmg[f]) & FULL_64) >> rsh[f]]
            att &= opp_occ
            while att:
                tl = att & -att
                append(f | ((tl.bit_length() - 1) << 6))
                att ^= tl
            queens ^= lsb

        att = KING_BB[ksq] & opp_occ
        while att:
            tl = att & -att
            append(ksq | ((tl.bit_length() - 1) << 6))
            att ^= tl

        return moves

    def gen_quiets(self) -> list[int]:
        """Generate all quiet moves (+ castling) when not in check."""
        moves = []
        append = moves.append
        bb = self.bb
        s = self.side
        all_occ = self.occ[0] | self.occ[1]
        empty = (~all_occ) & FULL_64

        if s == 0:
            wp = bb[WP]
            p1 = (wp << 8) & empty
            m = p1 & NOT_RANK_8
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t - 8) | (t << 6))
                m ^= lsb
            p2 = ((p1 & RANK_3) << 8) & empty
            while p2:
                lsb = p2 & -p2
                t = lsb.bit_length() - 1
                append((t - 16) | (t << 6) | (FLAG_DOUBLE << 16))
                p2 ^= lsb
            knights, bishops, rooks, queens = bb[WN], bb[WB], bb[WR], bb[WQ]
            ksq = self.king_sq[0]
        else:
            bp = bb[BP]
            p1 = (bp >> 8) & empty
            m = p1 & NOT_RANK_1
            while m:
                lsb = m & -m
                t = lsb.bit_length() - 1
                append((t + 8) | (t << 6))
                m ^= lsb
            p2 = ((p1 & RANK_6) >> 8) & empty
            while p2:
                lsb = p2 & -p2
                t = lsb.bit_length() - 1
                append((t + 16) | (t << 6) | (FLAG_DOUBLE << 16))
                p2 ^= lsb
            knights, bishops, rooks, queens = bb[BN], bb[BB], bb[BR], bb[BQ]
            ksq = self.king_sq[1]

        while knights:
            lsb = knights & -knights
            f = lsb.bit_length() - 1
            att = KNIGHT_BB[f] & empty
            while att:
                tl = att & -att
                append(f | ((tl.bit_length() - 1) << 6))
                att ^= tl
            knights ^= lsb

        btbl, bmsk, bmg, bsh = B_TBL, B_MASK, B_MAGIC, B_SHIFT
        while bishops:
            lsb = bishops & -bishops
            f = lsb.bit_length() - 1
            att = btbl[f][(((all_occ & bmsk[f]) * bmg[f]) & FULL_64) >> bsh[f]] & empty
            while att:
                tl = att & -att
                append(f | ((tl.bit_length() - 1) << 6))
                att ^= tl
            bishops ^= lsb

        rtbl, rmsk, rmg, rsh = R_TBL, R_MASK, R_MAGIC, R_SHIFT
        while rooks:
            lsb = rooks & -rooks
            f = lsb.bit_length() - 1
            att = rtbl[f][(((all_occ & rmsk[f]) * rmg[f]) & FULL_64) >> rsh[f]] & empty
            while att:
                tl = att & -att
                append(f | ((tl.bit_length() - 1) << 6))
                att ^= tl
            rooks ^= lsb

        while queens:
            lsb = queens & -queens
            f = lsb.bit_length() - 1
            att = (
                btbl[f][(((all_occ & bmsk[f]) * bmg[f]) & FULL_64) >> bsh[f]]
                | rtbl[f][(((all_occ & rmsk[f]) * rmg[f]) & FULL_64) >> rsh[f]]
            ) & empty
            while att:
                tl = att & -att
                append(f | ((tl.bit_length() - 1) << 6))
                att ^= tl
            queens ^= lsb

        att = KING_BB[ksq] & empty
        while att:
            tl = att & -att
            append(ksq | ((tl.bit_length() - 1) << 6))
            att ^= tl

        c = self.castling
        if c:
            if s == 0:
                if (c & 1) and (all_occ & 0x60) == 0:
                    if not self.is_attacked(5, 1) and not self.is_attacked(6, 1):
                        append(4 | (6 << 6) | (FLAG_CASTLE << 16))
                if (c & 2) and (all_occ & 0x0E) == 0:
                    if not self.is_attacked(3, 1) and not self.is_attacked(2, 1):
                        append(4 | (2 << 6) | (FLAG_CASTLE << 16))
            else:
                if (c & 4) and (all_occ & (0x60 << 56)) == 0:
                    if not self.is_attacked(61, 0) and not self.is_attacked(62, 0):
                        append(60 | (62 << 6) | (FLAG_CASTLE << 16))
                if (c & 8) and (all_occ & (0x0E << 56)) == 0:
                    if not self.is_attacked(59, 0) and not self.is_attacked(58, 0):
                        append(60 | (58 << 6) | (FLAG_CASTLE << 16))

        return moves

    # -------------------------------------------------------------------------
    # BITBOARD STATIC EXCHANGE EVALUATION (SEE)
    # -------------------------------------------------------------------------
    def see_ge(self, move: int, threshold: int = 0) -> bool:
        f = move & 63
        t = (move >> 6) & 63
        promo = (move >> 12) & 15
        flag = move >> 16

        b = self.b
        s = self.side
        val = 100 if flag == FLAG_EP else SEE_VAL[b[t]]

        if promo:
            val += SEE_VAL[promo] - 100
            next_v = SEE_VAL[promo]
        else:
            next_v = SEE_VAL[b[f]]

        balance = val - threshold
        if balance < 0:
            return False
        balance -= next_v
        if balance >= 0:
            return True

        bb = self.bb
        if balance <= -101:
            if (PAWN_ATT_W[t] & bb[BP]) if s == 0 else (PAWN_ATT_B[t] & bb[WP]):
                return False

        occ = ((self.occ[0] | self.occ[1]) ^ (1 << f)) & ~(1 << t)
        if flag == FLAG_EP:
            occ ^= 1 << (t - 8 if s == 0 else t + 8)

        diag_sliders = bb[WB] | bb[WQ] | bb[BB] | bb[BQ]
        orth_sliders = bb[WR] | bb[WQ] | bb[BR] | bb[BQ]

        b_tbl, b_msk, b_mg, b_sh = B_TBL, B_MASK, B_MAGIC, B_SHIFT
        r_tbl, r_msk, r_mg, r_sh = R_TBL, R_MASK, R_MAGIC, R_SHIFT

        attackers = (
            (PAWN_ATT_B[t] & bb[WP])
            | (PAWN_ATT_W[t] & bb[BP])
            | (KNIGHT_BB[t] & (bb[WN] | bb[BN]))
            | (KING_BB[t] & (bb[WK] | bb[BK]))
            | (b_tbl[t][(((occ & b_msk[t]) * b_mg[t]) & FULL_64) >> b_sh[t]] & diag_sliders)
            | (r_tbl[t][(((occ & r_msk[t]) * r_mg[t]) & FULL_64) >> r_sh[t]] & orth_sliders)
        ) & occ

        stm = s ^ 1
        res = 1
        side_occ = self.occ

        while True:
            my_att = attackers & side_occ[stm]
            if not my_att:
                break

            off = 0 if stm == 0 else 6
            sub = my_att & bb[1 + off]
            if sub:
                pt_val = 100
                x_diag, x_orth = True, False
            else:
                sub = my_att & bb[2 + off]
                if sub:
                    pt_val = 320
                    x_diag, x_orth = False, False
                else:
                    sub = my_att & bb[3 + off]
                    if sub:
                        pt_val = 330
                        x_diag, x_orth = True, False
                    else:
                        sub = my_att & bb[4 + off]
                        if sub:
                            pt_val = 500
                            x_diag, x_orth = False, True
                        else:
                            sub = my_att & bb[5 + off]
                            if sub:
                                pt_val = 900
                                x_diag, x_orth = True, True
                            else:
                                if attackers & side_occ[stm ^ 1]:
                                    break
                                res ^= 1
                                break

            res ^= 1
            balance = -balance - 1 - pt_val
            if balance >= 0:
                break

            occ ^= sub & -sub
            if x_diag:
                attackers |= b_tbl[t][(((occ & b_msk[t]) * b_mg[t]) & FULL_64) >> b_sh[t]] & diag_sliders
            if x_orth:
                attackers |= r_tbl[t][(((occ & r_msk[t]) * r_mg[t]) & FULL_64) >> r_sh[t]] & orth_sliders
            attackers &= occ
            stm ^= 1

        return bool(res)

    # -------------------------------------------------------------------------
    # LAZY INCREMENTAL NNUE EVALUATION
    # -------------------------------------------------------------------------
    def refresh_acc(self):
        ply = self.ply
        valid = self.acc_valid
        if valid < ply:
            acc_rows = self.acc_rows
            deltas = self.delta_stack
            w1 = W1_ROWS
            for k in range(valid + 1, ply + 1):
                d = deltas[k - 1]
                dst = acc_rows[k]
                src = acc_rows[k - 1]
                if d is None:
                    _NP_COPYTO(dst, src)
                else:
                    sub1, add1, sub2, add2 = d
                    _NP_SUB(src, w1[sub1], out=dst)
                    _NP_ADD(dst, w1[add1], out=dst)
                    if sub2 >= 0:
                        _NP_SUB(dst, w1[sub2], out=dst)
                        if add2 >= 0:
                            _NP_ADD(dst, w1[add2], out=dst)
            self.acc_valid = ply

    def evaluate(self) -> int:
        bb = self.bb
        if (bb[WP] | bb[BP] | bb[WR] | bb[BR] | bb[WQ] | bb[BQ]) == 0:
            if (bb[WN] | bb[WB] | bb[BN] | bb[BB]).bit_count() <= 1:
                return 0

        if self.acc_valid < self.ply:
            self.refresh_acc()

        buf = self._buf
        _NP_CLIP(self.acc_rows[self.ply], 0.0, 1.0, out=buf)
        _NP_MUL(buf, buf, out=buf)

        phase = self.phase
        bucket = (23 if phase > 23 else phase) // 3
        side = self.side
        comb_mat = COMB_SIDE0[bucket] if side == 0 else COMB_SIDE1[bucket]
        comb_buf = self._comb_buf
        l2_head = self._l2_head
        _NP_DOT(comb_mat, self._buf_flat, out=comb_buf)
        _NP_ADD(l2_head, FC1_B, out=l2_head)
        _NP_MAX(l2_head, 0.0, out=l2_head)
        score = int(_NP_DOT(l2_head, W2_TUPLE[bucket]) + float(comb_buf[NNUE_L2]) + B2_TUPLE[bucket])

        if phase <= 6:
            if score > 250:
                opp_ksq = self.king_sq[side ^ 1]
                own_ksq = self.king_sq[side]
                mop = CENTER_DIST[opp_ksq] * 14 + (14 - KING_DIST[own_ksq][opp_ksq]) * 6
                score += (mop * (7 - phase)) // 7
            elif score < -250:
                own_ksq = self.king_sq[side]
                opp_ksq = self.king_sq[side ^ 1]
                mop = CENTER_DIST[own_ksq] * 14 + (14 - KING_DIST[own_ksq][opp_ksq]) * 6
                score -= (mop * (7 - phase)) // 7

        return score


# =============================================================================
# MOVE-PATH TREE NODE (Keyed strictly by move edges; ZERO position tables)
# =============================================================================
class _PathNode:
    __slots__ = ("best_move", "children")

    def __init__(self):
        self.best_move = 0
        self.children = {}


class _SearchTimeout(Exception):
    pass


# =============================================================================
# ALPHA-BETA PVS SEARCHER (Staged movegen, Move-Path Tree, ContHist, PST)
# =============================================================================
class _Searcher:
    __slots__ = (
        "hard_deadline", "soft_deadline", "nodes",
        "killers", "history", "countermoves", "conthist", "caphist",
        "static_evals", "prev_piece", "prev_to",
        "pv_table", "prev_pv", "best_move", "path_root",
    )

    def __init__(self, start_time: float, hard_sec: float, soft_sec: float):
        self.hard_deadline = start_time + hard_sec
        self.soft_deadline = start_time + soft_sec
        self.nodes = 0
        self.killers = [[0, 0] for _ in range(MAX_PLY + 4)]
        self.history = [[[0] * 64 for _ in range(64)] for _ in range(2)]
        self.countermoves = [[[0] * 64 for _ in range(64)] for _ in range(2)]
        self.conthist = [None] * 832
        self.caphist = [[[0] * 7 for _ in range(64)] for _ in range(13)]
        self.static_evals = [None] * (MAX_PLY + 4)
        self.prev_piece = [0] * (MAX_PLY + 4)
        self.prev_to = [-1] * (MAX_PLY + 4)
        self.pv_table = [[] for _ in range(MAX_PLY + 4)]
        self.prev_pv = []
        self.best_move = 0
        self.path_root = _PathNode()

    def _reward_cutoff(
        self,
        ply: int,
        side: int,
        best_mv: int,
        quiets: list[tuple[int, int]],
        depth: int,
        prev_from: int,
        prev_to: int,
        moved_p: int,
    ):
        k = self.killers[ply]
        if best_mv != k[0]:
            k[1] = k[0]
            k[0] = best_mv
        if prev_from >= 0:
            self.countermoves[side][prev_from][prev_to] = best_mv

        f = best_mv & 63
        t = (best_mv >> 6) & 63
        bonus = min(1600, depth * depth * 16)
        hist = self.history[side]
        h = hist[f][t]
        hist[f][t] = h + bonus - (h * bonus) // 16384

        ch_row = None
        if ply > 0:
            pf = self.prev_piece[ply - 1]
            pt = self.prev_to[ply - 1]
            if pf > 0 and pt >= 0:
                ch_idx = (pf << 6) | pt
                ch_row = self.conthist[ch_idx]
                if ch_row is None:
                    ch_row = [[0] * 64 for _ in range(13)]
                    self.conthist[ch_idx] = ch_row
                cv = ch_row[moved_p][t]
                ch_row[moved_p][t] = cv + bonus - (cv * bonus) // 16384

        ch2_row = None
        if ply > 1:
            pf2 = self.prev_piece[ply - 2]
            pt2 = self.prev_to[ply - 2]
            if pf2 > 0 and pt2 >= 0:
                ch2_idx = (pf2 << 6) | pt2
                ch2_row = self.conthist[ch2_idx]
                if ch2_row is None:
                    ch2_row = [[0] * 64 for _ in range(13)]
                    self.conthist[ch2_idx] = ch2_row
                b2 = bonus >> 1
                cv2 = ch2_row[moved_p][t]
                ch2_row[moved_p][t] = cv2 + b2 - (cv2 * b2) // 16384

        malus = bonus >> 1
        malus_ch = bonus // 3
        malus_ch2 = bonus >> 2
        for qm, qmp in quiets:
            if qm == best_mv:
                continue
            qf = qm & 63
            qt = (qm >> 6) & 63
            qh = hist[qf][qt]
            hist[qf][qt] = qh - malus - (qh * malus) // 16384
            if ch_row is not None:
                cv = ch_row[qmp][qt]
                ch_row[qmp][qt] = cv - malus_ch - (cv * malus_ch) // 16384
            if ch2_row is not None:
                cv2 = ch2_row[qmp][qt]
                ch2_row[qmp][qt] = cv2 - malus_ch2 - (cv2 * malus_ch2) // 16384

    def _reward_cap_cutoff(
        self,
        best_mv: int,
        moved_p: int,
        cap_pt: int,
        caps_tried: list[tuple[int, int, int]],
        depth: int,
    ):
        bonus = min(1600, depth * depth * 16)
        caphist = self.caphist
        t = (best_mv >> 6) & 63
        if cap_pt:
            v = caphist[moved_p][t][cap_pt]
            caphist[moved_p][t][cap_pt] = v + bonus - (v * bonus) // 16384
        malus = bonus >> 1
        for cmv, cmp, c_cpt in caps_tried:
            if cmv == best_mv or not c_cpt:
                continue
            ct = (cmv >> 6) & 63
            v = caphist[cmp][ct][c_cpt]
            caphist[cmp][ct][c_cpt] = v - malus - (v * malus) // 16384

    def _qsearch(
        self,
        board: FastBoard,
        alpha: int,
        beta: int,
        ply: int,
        qply: int,
        in_check: bool,
    ) -> int:
        self.nodes += 1
        if (self.nodes & 63) == 0 and time.perf_counter() >= self.hard_deadline:
            raise _SearchTimeout()

        s = board.side
        opp = s ^ 1

        if in_check:
            if qply >= 6 or board.ply >= MAX_STACK - 2:
                return board.evaluate()
            evasions = board.gen_moves(True)
            b = board.b
            scored = []
            for m in evasions:
                t = (m >> 6) & 63
                sc = SEE_VAL[b[t]] * 10 if b[t] else 0
                promo = (m >> 12) & 15
                if promo:
                    sc += SEE_VAL[promo] * 10
                scored.append((sc, m))
            scored.sort(key=lambda x: x[0], reverse=True)

            best = -INF
            legal_count = 0
            for _, move in scored:
                board.make_move(move)
                if board.is_attacked(board.king_sq[s], opp):
                    board.unmake_move(move)
                    continue
                legal_count += 1
                if qply >= MAX_QPLY or board.ply >= MAX_STACK - 2:
                    score = -board.evaluate()
                else:
                    child_check = board.is_attacked(board.king_sq[opp], s)
                    score = -self._qsearch(board, -beta, -alpha, ply + 1, qply + 1, child_check)
                board.unmake_move(move)

                if score > best:
                    best = score
                    if score > alpha:
                        alpha = score
                        if alpha >= beta:
                            return best

            return -(MATE_SCORE - ply) if legal_count == 0 else best

        stand_pat = board.evaluate()
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat
        if qply >= MAX_QPLY or ply >= MAX_PLY or board.ply >= MAX_STACK - 2:
            return stand_pat

        promo_pawns = board.bb[WP] & RANK_7 if s == 0 else board.bb[BP] & RANK_2
        if not promo_pawns and stand_pat + 975 < alpha:
            return alpha

        tacticals = board.gen_captures()
        if not tacticals:
            return stand_pat

        b = board.b
        see_ge = board.see_ge
        caphist = self.caphist
        own_ksq = board.king_sq[s]
        opp_ksq = board.king_sq[opp]
        pinned = board.slider_blockers(own_ksq, opp) & board.occ[s]
        line_own = LINE_BB[own_ksq]

        scored = []
        append = scored.append
        delta_pad = 190 if qply >= 1 else 220
        for m in tacticals:
            f = m & 63
            t = (m >> 6) & 63
            flag = m >> 16
            if f != own_ksq and flag != FLAG_EP and (pinned & (1 << f)) and not (line_own[f] & (1 << t)):
                continue
            promo = (m >> 12) & 15
            cap_p = b[t]
            vic = 100 if flag == FLAG_EP else SEE_VAL[cap_p]
            mp = b[f]
            att = SEE_VAL[mp]

            if not promo and stand_pat + vic + delta_pad < alpha:
                continue
            if not promo and vic < att and not see_ge(m, 0):
                continue

            cap_pt = 1 if flag == FLAG_EP else PIECE_TYPE[cap_p]
            sc = 10 * vic - att + (SEE_VAL[promo] * 10 if promo else 0) + (caphist[mp][t][cap_pt] >> 5 if cap_pt else 0)
            append((sc, m))

        if not scored:
            return stand_pat
        if len(scored) > 1:
            scored.sort(key=lambda x: x[0], reverse=True)

        dc_cand = board.slider_blockers(opp_ksq, s) & board.occ[s]
        all_occ = board.occ[0] | board.occ[1]
        chk_p = PAWN_ATT_B[opp_ksq] if s == 0 else PAWN_ATT_W[opp_ksq]
        chk_n = KNIGHT_BB[opp_ksq]
        chk_b = B_TBL[opp_ksq][(((all_occ & B_MASK[opp_ksq]) * B_MAGIC[opp_ksq]) & FULL_64) >> B_SHIFT[opp_ksq]]
        chk_r = R_TBL[opp_ksq][(((all_occ & R_MASK[opp_ksq]) * R_MAGIC[opp_ksq]) & FULL_64) >> R_SHIFT[opp_ksq]]
        chk_masks = (0, chk_p, chk_n, chk_b, chk_r, chk_b | chk_r, 0)
        line_opp = LINE_BB[opp_ksq]

        best = stand_pat
        for _, move in scored:
            f = move & 63
            t = (move >> 6) & 63
            promo = (move >> 12) & 15
            flag = move >> 16
            mp = b[f]
            board.make_move(move)
            if f == own_ksq or flag == FLAG_EP:
                if board.is_attacked(board.king_sq[s], opp):
                    board.unmake_move(move)
                    continue
            if promo or flag == FLAG_EP:
                child_check = board.is_attacked(opp_ksq, s)
            else:
                child_check = bool((1 << t) & chk_masks[PIECE_TYPE[mp]]) or (
                    bool(dc_cand & (1 << f)) and not (line_opp[f] & (1 << t))
                )
            score = -self._qsearch(board, -beta, -alpha, ply + 1, qply + 1, child_check)
            board.unmake_move(move)

            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        return best

        return best

    def _negamax(
        self,
        board: FastBoard,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        allow_null: bool,
        in_check: bool,
        extensions: int,
        prev_from: int,
        prev_to: int,
        path_node: _PathNode | None,
    ) -> int:
        self.nodes += 1
        if (self.nodes & 63) == 0 and time.perf_counter() >= self.hard_deadline:
            raise _SearchTimeout()

        self.pv_table[ply] = []

        if ply > 0:
            hm = board.halfmove
            if hm >= 100 and not in_check:
                return 0
            if hm >= 4:
                rs = board.rep_stack
                key = board.key
                limit = ply - hm
                if limit < 0:
                    limit = 0
                for i in range(ply - 2, limit - 1, -2):
                    rk = rs[i]
                    if rk == -1:
                        break
                    if rk == key:
                        return 0

        if in_check and extensions < MAX_EXTENSIONS and ply < MAX_PLY - 4:
            depth += 1
            extensions += 1

        if depth <= 0 or ply >= MAX_PLY:
            return self._qsearch(board, alpha, beta, ply, 0, in_check)

        # Mate distance pruning
        if alpha < -MATE_SCORE + ply:
            alpha = -MATE_SCORE + ply
        if beta > MATE_SCORE - ply - 1:
            beta = MATE_SCORE - ply - 1
        if alpha >= beta:
            return alpha

        is_pv = (beta - alpha) > 1
        static_eval = None
        improving = 0

        if not in_check:
            static_eval = board.evaluate()
            self.static_evals[ply] = static_eval
            if ply >= 2 and self.static_evals[ply - 2] is not None and static_eval > self.static_evals[ply - 2]:
                improving = 1

            # Reverse Futility Pruning
            if not is_pv and depth <= 4 and abs(beta) < MATE_BOUND:
                if static_eval - (95 - 15 * improving) * depth >= beta:
                    return static_eval

            # Razoring
            if not is_pv and depth <= 2 and abs(alpha) < MATE_BOUND:
                if static_eval + (220 if depth == 1 else 420) <= alpha:
                    q_score = self._qsearch(board, alpha, beta, ply, 0, False)
                    if q_score <= alpha:
                        return q_score

            # Null Move Pruning
            if allow_null and not is_pv and ply > 0 and depth >= 3 and static_eval >= beta and abs(beta) < MATE_BOUND:
                bb = board.bb
                s = board.side
                non_pawn = (
                    (bb[WN] | bb[WB] | bb[WR] | bb[WQ])
                    if s == 0
                    else (bb[BN] | bb[BB] | bb[BR] | bb[BQ])
                )
                has_heavy = (bb[WR] | bb[WQ]) if s == 0 else (bb[BR] | bb[BQ])
                if has_heavy or (non_pawn & (non_pawn - 1)):
                    r = 2 + (depth >> 2)
                    board.make_null()
                    self.prev_piece[ply] = 0
                    self.prev_to[ply] = -1
                    null_score = -self._negamax(
                        board, depth - 1 - r, -beta, -beta + 1,
                        ply + 1, False, False, extensions, -1, -1, None,
                    )
                    board.unmake_null()
                    if null_score >= beta:
                        return beta
        else:
            self.static_evals[ply] = None

        # Determine preferred move from move-path node (or previous PV)
        pv_move = 0
        children_dict = None
        if path_node is not None:
            if path_node.best_move:
                pv_move = path_node.best_move
            if ply <= 5:
                children_dict = path_node.children
        if pv_move == 0 and is_pv and ply < len(self.prev_pv):
            pv_move = self.prev_pv[ply]

        s = board.side
        opp = s ^ 1
        b = board.b
        see_ge = board.see_ge
        k0, k1 = self.killers[ply]
        cm = self.countermoves[s][prev_from][prev_to] if prev_from >= 0 else 0
        hist = self.history[s]
        caphist = self.caphist
        pf = self.prev_piece[ply - 1] if ply > 0 else 0
        pt_prev = self.prev_to[ply - 1] if ply > 0 else -1
        ch_row = self.conthist[(pf << 6) | pt_prev] if (pf > 0 and pt_prev >= 0) else None
        pf2 = self.prev_piece[ply - 2] if ply > 1 else 0
        pt2_prev = self.prev_to[ply - 2] if ply > 1 else -1
        ch2_row = self.conthist[(pf2 << 6) | pt2_prev] if (pf2 > 0 and pt2_prev >= 0) else None
        lmr_row = LMR_TABLE[depth if depth <= MAX_DEPTH else MAX_DEPTH]

        # Precompute pin mask & enemy king check geometry once per node
        own_ksq = board.king_sq[s]
        opp_ksq = board.king_sq[opp]
        pinned = (board.slider_blockers(own_ksq, opp) & board.occ[s]) if not in_check else 0
        dc_cand = board.slider_blockers(opp_ksq, s) & board.occ[s]
        all_occ = board.occ[0] | board.occ[1]
        chk_p = PAWN_ATT_B[opp_ksq] if s == 0 else PAWN_ATT_W[opp_ksq]
        chk_n = KNIGHT_BB[opp_ksq]
        chk_b = B_TBL[opp_ksq][(((all_occ & B_MASK[opp_ksq]) * B_MAGIC[opp_ksq]) & FULL_64) >> B_SHIFT[opp_ksq]]
        chk_r = R_TBL[opp_ksq][(((all_occ & R_MASK[opp_ksq]) * R_MAGIC[opp_ksq]) & FULL_64) >> R_SHIFT[opp_ksq]]
        chk_masks = (0, chk_p, chk_n, chk_b, chk_r, chk_b | chk_r, 0)
        line_opp = LINE_BB[opp_ksq]
        line_own = LINE_BB[own_ksq]

        can_futility = not is_pv and not in_check and depth <= 2 and abs(alpha) < MATE_BOUND
        futility_margin = 165 * depth + 10
        lmp_limit = (0, 6, 12, 20)[depth] if (not is_pv and not in_check and depth <= 3) else 999

        best_score = -INF
        best_move = 0
        legal_count = 0
        searched_count = 0
        quiets_tried = []
        caps_tried = []

        tried_pv = 0
        bad_caps = []
        tried_special = set()

        stage = 6 if in_check else 0
        while stage <= 6:
            stage_kind = stage
            stage_list = None
            if stage == 0:
                stage = 1
                if pv_move and board.is_pseudo_legal(pv_move):
                    tried_pv = pv_move
                    tried_special.add(pv_move)
                    stage_list = (pv_move,)
            elif stage == 1:
                stage = 2
                caps = board.gen_captures()
                good_caps = []
                for m in caps:
                    if m == tried_pv:
                        continue
                    f = m & 63
                    t = (m >> 6) & 63
                    mp = b[f]
                    if f != own_ksq and (pinned & (1 << f)) and not (line_own[f] & (1 << t)):
                        continue
                    promo = (m >> 12) & 15
                    flag = m >> 16
                    cap_p = b[t]
                    cap_pt = 1 if flag == FLAG_EP else PIECE_TYPE[cap_p]
                    vic = 100 if flag == FLAG_EP else SEE_VAL[cap_p]
                    att = SEE_VAL[mp]
                    mvv = 10 * vic - att + (SEE_VAL[promo] * 10 if promo else 0)
                    if cap_pt:
                        mvv += caphist[mp][t][cap_pt] >> 5
                    if vic >= att or promo or see_ge(m, 0):
                        good_caps.append((mvv, m))
                    else:
                        bad_caps.append((mvv, m))
                if good_caps:
                    if len(good_caps) > 1:
                        good_caps.sort(key=lambda x: x[0], reverse=True)
                    stage_list = [m for _, m in good_caps]
            elif stage == 2:
                stage = 3
                sp_list = []
                for sp_m in (k0, k1, cm):
                    if sp_m and sp_m not in tried_special:
                        if b[(sp_m >> 6) & 63] == 0 and ((sp_m >> 12) & 15) == 0 and (sp_m >> 16) != FLAG_EP:
                            if board.is_pseudo_legal(sp_m):
                                tried_special.add(sp_m)
                                sp_list.append(sp_m)
                if sp_list:
                    stage_list = sp_list
            elif stage == 3:
                stage = 4
                quiets = board.gen_quiets()
                filt_q = []
                for m in quiets:
                    if m in tried_special:
                        continue
                    f = m & 63
                    t = (m >> 6) & 63
                    if f != own_ksq and (pinned & (1 << f)) and not (line_own[f] & (1 << t)):
                        continue
                    filt_q.append(m)
                if filt_q:
                    pol_q = _policy_move_scores(board, filt_q) if (ply == 1 and depth >= 3 and POLICY_DATA is not None) else None
                    scored_q = []
                    for i_q, m in enumerate(filt_q):
                        f = m & 63
                        t = (m >> 6) & 63
                        mp = b[f]
                        sc = hist[f][t] + ((PST[mp][t] - PST[mp][f]) >> 2)
                        if ch_row is not None:
                            sc += ch_row[mp][t]
                        if ch2_row is not None:
                            sc += ch2_row[mp][t] >> 1
                        if (m >> 16) == FLAG_CASTLE:
                            sc += 60
                        elif ((1 << t) & chk_masks[PIECE_TYPE[mp]]) or ((dc_cand & (1 << f)) and not (line_opp[f] & (1 << t))):
                            sc += 60_000
                        if pol_q is not None:
                            sc += int(pol_q[i_q] * 80)
                        scored_q.append((sc, m))
                    if len(scored_q) > 1:
                        scored_q.sort(key=lambda x: x[0], reverse=True)
                    stage_list = [m for _, m in scored_q]
            elif stage == 4:
                stage = 5
                promo_pawns = board.bb[WP] & RANK_7 if s == 0 else board.bb[BP] & RANK_2
                if promo_pawns:
                    up_list = []
                    q_pr = WQ if s == 0 else BQ
                    for m in board.gen_moves(False):
                        pr = (m >> 12) & 15
                        if pr and pr != q_pr and m != tried_pv:
                            up_list.append(m)
                    if up_list:
                        stage_list = up_list
            elif stage == 5:
                stage = 7
                if bad_caps:
                    if len(bad_caps) > 1:
                        bad_caps.sort(key=lambda x: x[0], reverse=True)
                    stage_list = [m for _, m in bad_caps]
            else:
                # stage == 6: in_check evasions
                stage = 7
                moves = board.gen_moves(True)
                scored = []
                for m in moves:
                    if m == pv_move:
                        sc = 10_000_000
                    else:
                        f = m & 63
                        t = (m >> 6) & 63
                        promo = (m >> 12) & 15
                        flag = m >> 16
                        cap = b[t]
                        mp = b[f]
                        if cap or flag == FLAG_EP:
                            cap_pt = 1 if flag == FLAG_EP else PIECE_TYPE[cap]
                            vic = 100 if flag == FLAG_EP else SEE_VAL[cap]
                            att = SEE_VAL[mp]
                            mvv = 10 * vic - att + (SEE_VAL[promo] * 10 if promo else 0) + (caphist[mp][t][cap_pt] >> 4)
                            sc = (2_000_000 + mvv) if (vic >= att or see_ge(m, 0)) else (-500_000 + mvv)
                        elif promo:
                            sc = 1_500_000 + SEE_VAL[promo] * 10
                        elif m == k0:
                            sc = 900_000
                        elif m == k1:
                            sc = 850_000
                        elif m == cm:
                            sc = 800_000
                        else:
                            sc = hist[f][t] + ((PST[mp][t] - PST[mp][f]) >> 2)
                            if ch_row is not None:
                                sc += ch_row[mp][t]
                            if ch2_row is not None:
                                sc += ch2_row[mp][t] >> 1
                    scored.append((sc, m))
                if scored:
                    if len(scored) > 1:
                        scored.sort(key=lambda x: x[0], reverse=True)
                    stage_list = [m for _, m in scored]

            if not stage_list:
                continue

            for m in stage_list:
                f = m & 63
                t = (m >> 6) & 63
                promo = (m >> 12) & 15
                flag = m >> 16
                moved_p = b[f]
                cap_p = b[t]
                cap_pt = 1 if flag == FLAG_EP else PIECE_TYPE[cap_p]

                if stage_kind == 3:
                    is_quiet = True
                    is_special = (flag == FLAG_CASTLE)
                    bad_cap = False
                elif stage_kind == 1:
                    is_quiet = False
                    is_special = False
                    bad_cap = False
                elif stage_kind == 2:
                    is_quiet = True
                    is_special = True
                    bad_cap = False
                elif stage_kind == 5:
                    is_quiet = False
                    is_special = False
                    bad_cap = True
                elif stage_kind == 4:
                    is_quiet = False
                    is_special = False
                    bad_cap = False
                else:
                    is_quiet = (cap_p == 0) and (promo == 0) and (flag != FLAG_EP)
                    is_special = (stage_kind == 0) or (m == k0) or (m == k1) or (m == cm) or (flag == FLAG_CASTLE)
                    bad_cap = False

                f_bit = 1 << f
                t_bit = 1 << t

                if not in_check and stage_kind != 3 and f != own_ksq and flag != FLAG_EP:
                    if (pinned & f_bit) and not (line_own[f] & t_bit):
                        continue

                if not promo and flag != FLAG_CASTLE and flag != FLAG_EP:
                    child_check = bool(t_bit & chk_masks[PIECE_TYPE[moved_p]]) or (
                        bool(dc_cand & f_bit) and not (line_opp[f] & t_bit)
                    )
                else:
                    child_check = False

                is_passed_push = is_quiet and (
                    (moved_p == WP and (t >> 3) >= 6) or (moved_p == BP and (t >> 3) <= 1)
                )

                if (
                    searched_count > 0
                    and is_quiet
                    and not child_check
                    and not is_special
                    and not is_passed_push
                    and best_score > -MATE_BOUND
                    and not promo
                    and flag != FLAG_EP
                    and flag != FLAG_CASTLE
                ):
                    if searched_count >= lmp_limit:
                        if f != own_ksq:
                            legal_count += 1
                        continue
                    if can_futility and static_eval + futility_margin <= alpha:
                        if f != own_ksq:
                            legal_count += 1
                        continue
                    if (
                        stage_kind == 3
                        and not is_pv
                        and depth <= 2
                        and moved_p != WP and moved_p != BP
                        and not see_ge(m, -60 * depth)
                    ):
                        if f != own_ksq:
                            legal_count += 1
                        continue

                board.make_move(m)
                if in_check or f == own_ksq or flag == FLAG_EP:
                    if board.is_attacked(board.king_sq[s], opp):
                        board.unmake_move(m)
                        continue

                legal_count += 1
                if promo or flag == FLAG_CASTLE or flag == FLAG_EP:
                    child_check = board.is_attacked(board.king_sq[opp], s)

                self.prev_piece[ply] = moved_p
                self.prev_to[ply] = t
                c_node = None
                if children_dict is not None:
                    c_node = children_dict.get(m)
                    if c_node is None and depth >= 2:
                        c_node = _PathNode()
                        children_dict[m] = c_node

                child_ext = extensions
                child_depth = depth - 1
                if is_pv and extensions < MAX_EXTENSIONS and not in_check:
                    if (cap_pt and prev_to >= 0 and t == prev_to) or is_passed_push:
                        child_depth += 1
                        child_ext += 1

                if searched_count == 0:
                    score = -self._negamax(
                        board, child_depth, -beta, -alpha,
                        ply + 1, True, child_check, child_ext, f, t, c_node,
                    )
                else:
                    reduction = 0
                    if (
                        depth >= 3
                        and searched_count >= 2
                        and is_quiet
                        and not is_special
                        and not in_check
                        and not child_check
                        and not is_passed_push
                    ):
                        reduction = lmr_row[searched_count if searched_count < 64 else 63]
                        if is_pv:
                            reduction -= 1
                        if not improving:
                            reduction += 1
                        hs = hist[f][t] + (ch_row[moved_p][t] if ch_row is not None else 0) + (ch2_row[moved_p][t] >> 1 if ch2_row is not None else 0)
                        if hs > 8000:
                            reduction -= 1
                        elif hs < -4000:
                            reduction += 1
                        if reduction < 0:
                            reduction = 0
                        elif child_depth - reduction < 1:
                            reduction = max(0, child_depth - 1)
                    elif bad_cap and depth >= 3 and not child_check and not is_pv:
                        reduction = 1

                    score = -self._negamax(
                        board, child_depth - reduction, -alpha - 1, -alpha,
                        ply + 1, True, child_check, child_ext, f, t, c_node,
                    )
                    if reduction > 0 and score > alpha:
                        score = -self._negamax(
                            board, child_depth, -alpha - 1, -alpha,
                            ply + 1, True, child_check, child_ext, f, t, c_node,
                        )
                    if score > alpha and score < beta:
                        score = -self._negamax(
                            board, child_depth, -beta, -alpha,
                            ply + 1, True, child_check, child_ext, f, t, c_node,
                        )

                board.unmake_move(m)
                searched_count += 1
                if is_quiet:
                    quiets_tried.append((m, moved_p))
                elif cap_pt:
                    caps_tried.append((m, moved_p, cap_pt))

                if score > best_score:
                    best_score = score
                    best_move = m
                    if score > alpha:
                        alpha = score
                        if is_pv:
                            self.pv_table[ply] = [m] + self.pv_table[ply + 1]
                        if alpha >= beta:
                            if path_node is not None:
                                path_node.best_move = m
                            if is_quiet:
                                self._reward_cutoff(ply, s, m, quiets_tried, depth, prev_from, prev_to, moved_p)
                            elif cap_pt:
                                self._reward_cap_cutoff(m, moved_p, cap_pt, caps_tried, depth)
                            return best_score

        if legal_count == 0:
            return -(MATE_SCORE - ply) if in_check else 0
        if path_node is not None and best_move:
            path_node.best_move = best_move
        return best_score

    def _search_root(
        self,
        board: FastBoard,
        ordered: list[int],
        depth: int,
        alpha: int,
        beta: int,
    ):
        s = board.side
        opp = s ^ 1
        best_score = -INF
        iter_best = ordered[0]
        iter_pv = [iter_best]
        children_dict = self.path_root.children

        for idx, move in enumerate(ordered):
            if idx > 0 and time.perf_counter() >= self.hard_deadline:
                raise _SearchTimeout()

            f = move & 63
            t = (move >> 6) & 63
            self.prev_piece[0] = board.b[f]
            self.prev_to[0] = t
            c_node = children_dict.get(move)
            if c_node is None:
                c_node = _PathNode()
                children_dict[move] = c_node

            board.make_move(move)
            child_check = board.is_attacked(board.king_sq[opp], s)

            if idx == 0:
                score = -self._negamax(
                    board, depth - 1, -beta, -alpha,
                    1, True, child_check, 0, f, t, c_node,
                )
            else:
                score = -self._negamax(
                    board, depth - 1, -alpha - 1, -alpha,
                    1, True, child_check, 0, f, t, c_node,
                )
                if score > alpha and score < beta:
                    score = -self._negamax(
                        board, depth - 1, -beta, -alpha,
                        1, True, child_check, 0, f, t, c_node,
                    )

            board.unmake_move(move)

            if score > best_score:
                best_score = score
                iter_best = move
                if score > alpha:
                    alpha = score
                    iter_pv = [move] + self.pv_table[1]
                    self.best_move = move
                    self.path_root.best_move = move
                    if alpha >= beta:
                        break

        return best_score, iter_best, iter_pv

    def search(self, board: FastBoard) -> tuple[int, int, int]:
        s = board.side
        opp = s ^ 1
        root_in_check = board.is_attacked(board.king_sq[s], opp)

        legal_root = []
        for m in board.gen_moves(root_in_check):
            board.make_move(m)
            if not board.is_attacked(board.king_sq[s], opp):
                legal_root.append(m)
            board.unmake_move(m)

        if not legal_root:
            return 0, 0, 0
        self.best_move = legal_root[0]
        if len(legal_root) == 1:
            return legal_root[0], 1, 1

        # Initial root ordering: captures (SEE/MVV-LVA), promos, PST delta + policy prior
        b = board.b
        see_ge = board.see_ge
        pol_root = _policy_move_scores(board, legal_root)
        init_scored = []
        for idx_r, m in enumerate(legal_root):
            f = m & 63
            t = (m >> 6) & 63
            promo = (m >> 12) & 15
            flag = m >> 16
            cap = b[t]
            pol_b = int(pol_root[idx_r] * 80) if pol_root is not None else 0
            if cap or flag == FLAG_EP:
                vic = 100 if flag == FLAG_EP else SEE_VAL[cap]
                att = SEE_VAL[b[f]]
                mvv = 10 * vic - att + (SEE_VAL[promo] * 10 if promo else 0) + (pol_b >> 2)
                sc = (2_000_000 + mvv) if (vic >= att or see_ge(m, 0)) else (-500_000 + mvv)
            elif promo:
                sc = 1_500_000 + SEE_VAL[promo] * 10 + (pol_b >> 2)
            else:
                mp = b[f]
                sc = (PST[mp][t] - PST[mp][f]) + (60 if flag == FLAG_CASTLE else 0) + pol_b
            init_scored.append((sc, m))
        init_scored.sort(key=lambda x: x[0], reverse=True)
        ordered = [m for _, m in init_scored]

        completed_depth = 0
        prev_score = 0

        try:
            for depth in range(1, MAX_DEPTH + 1):
                if depth >= 3 and time.perf_counter() >= self.soft_deadline:
                    break

                pv_move = self.prev_pv[0] if self.prev_pv else self.best_move
                if pv_move in ordered:
                    ordered.remove(pv_move)
                    ordered.insert(0, pv_move)

                if depth >= 4 and abs(prev_score) < MATE_BOUND:
                    delta = 35
                    alpha = prev_score - delta
                    beta = prev_score + delta
                else:
                    delta = INF
                    alpha = -INF
                    beta = INF

                while True:
                    score, move, pv = self._search_root(board, ordered, depth, alpha, beta)

                    if score <= alpha and alpha > -INF:
                        beta = (alpha + beta) // 2
                        alpha = max(-INF, alpha - delta)
                        delta *= 2
                        if delta > 500:
                            alpha, beta = -INF, INF
                    elif score >= beta and beta < INF:
                        self.best_move = move
                        self.prev_pv = pv
                        beta = min(INF, beta + delta)
                        delta *= 2
                        if delta > 500:
                            alpha, beta = -INF, INF
                        if move in ordered:
                            ordered.remove(move)
                            ordered.insert(0, move)
                    else:
                        self.best_move = move
                        self.prev_pv = pv
                        prev_score = score
                        break

                completed_depth = depth
                if abs(prev_score) >= MATE_BOUND:
                    break
        except _SearchTimeout:
            pass

        return self.best_move, completed_depth, self.nodes


# =============================================================================
# REQUIRED PUBLIC ENTRYPOINT
# =============================================================================
def get_move(fen: str) -> str:
    """Given a standard chess FEN, return one legal move in UCI format."""
    start = time.perf_counter()
    py_board = chess.Board(fen)
    legal_moves = list(py_board.legal_moves)

    if not legal_moves:
        raise ValueError("No legal moves available in the provided FEN.")
    if len(legal_moves) == 1:
        return legal_moves[0].uci()

    try:
        fb = FastBoard.from_chess_board(py_board)
        searcher = _Searcher(start, HARD_TIME_SEC, SOFT_TIME_SEC)
        best_int, _, _ = searcher.search(fb)
        if best_int:
            uci = move_to_uci(best_int)
            if chess.Move.from_uci(uci) in legal_moves:
                return uci
    except Exception:
        pass

    return legal_moves[0].uci()
