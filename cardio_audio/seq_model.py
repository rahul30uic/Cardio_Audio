"""Transformer pace-change forecaster (PyTorch).

Same task and labels as the gradient-boosted baseline in predictor.py —
slowdown / hold / surge over the next 2 minutes, thresholded at ±4% — but the
input is the raw sequence of the last ~3 minutes (speed + heart rate per
time-step, each normalized by that runner's median-so-far), not hand-built
aggregates. An auxiliary regression head forecasts mean heart rate over the
horizon, giving an RMSE comparable in spirit (not split) to the FitRec
benchmark literature.

Kept deliberately small: the dataset is noisy human data, not ImageNet.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .predictor import HORIZON_S, LOOKBACK_S, STEP_S, THRESH
from .runs import Run

SEQ_LEN = 16          # past time-steps fed to the model (~3 min at FitRec's dt)
N_CHANNELS = 2        # speed_rel, hr_rel per step
N_SCALARS = 2         # elapsed_min (scaled), frac_of_typical


def run_windows(run: Run, typical_min: float
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(seq, scalars, label, future_hr) windows for one run.
    Mirrors predictor.run_examples: same stride, same label rule, features
    computable live (medians are 'so far', never whole-run)."""
    s, hr = run.speed, run.hr
    n = len(s)
    lb = max(int(LOOKBACK_S / run.dt), 1)
    hz = max(int(HORIZON_S / run.dt), 1)
    step = max(int(STEP_S / run.dt), 1)
    start = max(lb, SEQ_LEN)
    if n - hz <= start:
        return (np.empty((0, SEQ_LEN, N_CHANNELS), np.float32),
                np.empty((0, N_SCALARS), np.float32),
                np.empty(0, np.int64), np.empty(0, np.float32))
    seqs, scalars, labels, fut_hrs = [], [], [], []
    for i in range(start, n - hz, step):
        past = np.nanmean(s[i - lb:i])
        fut = np.nanmean(s[i:i + hz])
        if not (np.isfinite(past) and np.isfinite(fut)) or past <= 0.3:
            continue
        rel = fut / past - 1.0
        med_s = np.nanmedian(s[:i])
        med_h = np.nanmedian(hr[:i])
        if not (np.isfinite(med_s) and med_s > 0 and np.isfinite(med_h) and med_h > 0):
            continue
        win_s = s[i - SEQ_LEN:i] / med_s
        win_h = hr[i - SEQ_LEN:i] / med_h
        seq = np.stack([win_s, win_h], axis=1).astype(np.float32)
        seq = np.nan_to_num(seq, nan=1.0)  # "at cruise" is the neutral value
        elapsed_min = i * run.dt / 60.0
        seqs.append(np.clip(seq, 0.0, 3.0))
        scalars.append([elapsed_min / 60.0,
                        elapsed_min / max(typical_min, 1.0)])
        labels.append(0 if rel < -THRESH else (2 if rel > THRESH else 1))
        fut_hrs.append(np.nanmean(hr[i:i + hz]))
    return (np.array(seqs, np.float32), np.array(scalars, np.float32),
            np.array(labels, np.int64), np.array(fut_hrs, np.float32))


def build_seq_dataset(crowd: list[list[Run]]):
    """Windows across a population, tagged with runner ids for group splits."""
    S, C, Y, H, G = [], [], [], [], []
    for rid, runs in enumerate(crowd):
        durs = [r.duration_min for r in runs]
        typical = float(np.median(durs)) if durs else 45.0
        for run in runs:
            s, c, y, h = run_windows(run, typical)
            if len(y):
                S.append(s); C.append(c); Y.append(y); H.append(h)
                G.append(np.full(len(y), rid))
    return (np.concatenate(S), np.concatenate(C), np.concatenate(Y),
            np.concatenate(H), np.concatenate(G))


class PaceFormer(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, n_layers: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Linear(N_CHANNELS, d_model)
        self.pos = nn.Parameter(torch.zeros(1, SEQ_LEN, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=4 * d_model, dropout=dropout,
            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.scalar_proj = nn.Linear(N_SCALARS, d_model)
        self.cls_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 3))
        self.hr_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, seq: torch.Tensor, scalars: torch.Tensor):
        x = self.embed(seq) + self.pos
        x = self.encoder(x)
        pooled = x.mean(dim=1) + self.scalar_proj(scalars)
        return self.cls_head(pooled), self.hr_head(pooled).squeeze(-1)
