# -*- coding: utf-8 -*-

"""
Module Name: spine_alignment_evaluation
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Resample paired spine and dendrite SWC skeletons to a fixed step, compute Chamfer/Hausdorff-style
    distances and overlap under a tolerance radius, optionally visualize with vedo, and append rows to CSV.

Functions:
    - read_swc, resample_swc: Load and uniformly resample edges.
    - metrics: Distance and overlap scores between point sets.
    - visualize_resampled_pair, main: QA plots and batch driver.

Usage:
    Configure ROOT, SWC_A_DIR, SWC_B_DIR, STEP, TOL; run main() for all filename pairs.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pathlib import Path
import os
from glob import glob
from vedo import Points, Lines, Plotter

# ========== User config ==========
SAMPLE_NAME = ""
STEP = 1.0       # resample step (µm)
TOL  = 15.0      # overlap tolerance radius (µm)
SHOW_RESAMPLE = False
# =============================

# ROOT     = r"D:\DATA\002_Zhaohu\data"
ROOT     = r"D:\DATA\002_Zhaohu\analysis_results\spine\data"
SWC_A_DIR = f"{ROOT}/spine_1um_split"
SWC_B_DIR = f"{ROOT}/swc_1um_split"
OUT_DIR   = f"{ROOT}"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_CSV = Path(OUT_DIR) / "spine_evaluation.csv"


# ================== Helpers ==================
def read_swc(path):
    return pd.read_csv(path, comment='#', delim_whitespace=True,
                       names=['n','type','x','y','z','r','parent'])

def resample_swc(df, step=1.0):
    """Resample edges to step µm; return stacked points (N,3) and segment list."""
    pts, segs = [], []
    for _, row in df.iterrows():
        pid = int(row.parent)
        if pid == -1:
            continue
        parent = df.loc[df['n'] == pid]
        if parent.empty:
            continue
        p1 = parent[['x','y','z']].to_numpy(dtype=float)[0]
        p2 = row[['x','y','z']].to_numpy(dtype=float)
        d  = np.linalg.norm(p2 - p1)
        n  = max(2, int(d / step))
        line = np.linspace(p1, p2, n)
        pts.append(line)
        segs.append(line)
    pts = np.vstack(pts).astype(float) if len(pts) else np.zeros((0,3))
    return pts, segs

def metrics(A, B, tol):
    if not len(A) or not len(B):
        return [np.nan]*6
    kdt_B, kdt_A = cKDTree(B), cKDTree(A)
    dA, _ = kdt_B.query(A, k=1)
    dB, _ = kdt_A.query(B, k=1)
    chamfer = 0.5*(dA.mean() + dB.mean())
    p95     = 0.5*(np.percentile(dA,95) + np.percentile(dB,95))
    haus    = max(dA.max(), dB.max())
    overlap_A = (dA <= tol).mean()
    overlap_B = (dB <= tol).mean()
    sym_overlap = 0.5*(overlap_A + overlap_B)
    return chamfer, p95, haus, overlap_A, overlap_B, sym_overlap

def _segs_to_lines(segs):
    lines = []
    for seg in segs:
        arr = np.asarray(seg, dtype=float)
        if arr.ndim != 2 or arr.shape[1] not in (2,3) or len(arr) < 2:
            continue
        if arr.shape[1] == 2:
            arr = np.column_stack([arr, np.zeros(arr.shape[0])])
        for i in range(len(arr) - 1):
            lines.append([arr[i].tolist(), arr[i+1].tolist()])
    return lines

def visualize_resampled_pair(A_segs, B_segs,
                             color_A='dodgerblue', color_B='tomato',
                             show_points=False, title="Resampled Skeletons (A vs B)"):
    plotter = Plotter(bg='white')
    lines_A = _segs_to_lines(A_segs)
    if lines_A:
        plotter += Lines(lines_A, c=color_A, lw=1.2, alpha=0.95).legend("A resampled")
        if show_points:
            ptsA = np.vstack([np.asarray(s, float) for s in A_segs if len(s) > 1])
            plotter += Points(ptsA, c=color_A, r=4, alpha=0.6)
    lines_B = _segs_to_lines(B_segs)
    if lines_B:
        plotter += Lines(lines_B, c=color_B, lw=1.2, alpha=0.95).legend("B resampled")
        if show_points:
            ptsB = np.vstack([np.asarray(s, float) for s in B_segs if len(s) > 1])
            plotter += Points(ptsB, c=color_B, r=4, alpha=0.6)
    plotter.show(axes=1)

# ================== Main ==================
def main():
    results = []

    swc_list = glob(f"{SWC_A_DIR}/*_dendrite.swc")
    def sort_key(key):
        name = key.replace('_dendrite.swc', '')
        parts = name.split('_')
        last_num = int(parts[-1])
        sample = "_".join(parts[:-1])
        return (sample, last_num)
    
    for SWC_A in sorted(swc_list, key=sort_key):
        SWC_B = f"{SWC_B_DIR}/{os.path.basename(SWC_A)}"
        if not os.path.exists(SWC_B):
            print(f"[SKIP] Missing pair: {SWC_B}")
            continue

        dfA, dfB = read_swc(SWC_A), read_swc(SWC_B)
        A_pts, A_segs = resample_swc(dfA, STEP)
        B_pts, B_segs = resample_swc(dfB, STEP)

        chamfer, p95, haus, oa, ob, sym = metrics(A_pts, B_pts, TOL)

        results.append({
            "name": f"{os.path.basename(SWC_A).replace('_dendrite.swc','')}",
            "chamfer(µm)": chamfer,
            "p95(µm)": p95,
            "hausdorff(µm)": haus,
            "A→B_overlap(%)": oa*100,
            "B→A_overlap(%)": ob*100,
            "sym_overlap(%)": sym*100,
        })

        if SHOW_RESAMPLE:
            visualize_resampled_pair(A_segs, B_segs, show_points=True,
                title=f"{os.path.basename(SWC_A)} (A vs B)")

        # incremental save
        df_out = pd.DataFrame(results)
        df_out.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')

if __name__ == "__main__":
    main()
