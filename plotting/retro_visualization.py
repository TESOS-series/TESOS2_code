#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Module Name: retro_visualization
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Export coronal-slice overlays of retrograde projection points on atlas label boundaries: CSV columns
    AP=x, ML=z, DV=y (µm); load annotation as TIFF or NRRD; bin along AP; emit SVGs per bin for WT, AD,
    and merged two-color figures (fixed pixel size, transparent background).

Functions:
    - Main pipeline functions for loading annotations, binning, boundary extraction, and SVG export.

Usage:
    Configure WT_DIR, AD_DIR, ANNOTATION_PATH, and bregma parameters; requires numpy, pandas, matplotlib,
    scikit-image, tifffile, and optionally pynrrd for NRRD.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

import os
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries
from skimage import measure

from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe

# ========== User-editable parameters ==========
WT_DIR = r"D:\DATA\002_Zhaohu\analysis_results\retro\data\WT"           # folder of WT CSVs
AD_DIR = r"D:\DATA\002_Zhaohu\analysis_results\retro\data\FAD"           # folder of AD CSVs
ANNOTATION_PATH = "path/to/annotation_25um.tif"  # or .nrrd; configure for your atlas
ANNOTATION_FORMAT = "tif"                      # "tif" or "nrrd"
RES_UM = 25                                    # annotation voxel size (µm / px), e.g. 25

# If you know bregma AP index, set it (more stable); else None and ensure x is bregma-referenced
BREGMA_AP_INDEX: Optional[int] = 216
BREGMA_AP_UM: float = 0.0

# CSV column mapping (coronal: ML=z, DV=y)
AP_COL, ML_COL, DV_COL = "x", "z", "y"

# Bin thickness (µm)
THICKNESS_LIST = [20, 50, 100, 200]

# Output and style
OUT_DIR = r"D:\DATA\002_Zhaohu\analysis_results\retro\visualization\without_labels\size20" 
WT_COLOR = "#20B1AA"     # teal
AD_COLOR = "#EE7620"     # orange
DOT_SIZE = 20# DOT_SIZE = 20
DOT_ALPHA = 0.85
OUTLINE_COLOR = "#8a8a8a"
OUTLINE_WIDTH = 0.4

# (Optional) region acronyms: atlas structure table CSV with id, acronym
STRUCTURE_CSV = None  # set to path/to/voxel_count_and_differences.csv or similar; None disables labels
LABEL_MIN_AREA_PX = 100   # skip tiny regions to reduce clutter
LABEL_MAX_COUNT   = 300    # max regions labeled per slice
LABEL_FONTSIZE    = 3

# TIF/NRRD axis order (adjust to your files)
# Example: TIFF stack pages=ML, rows=DV, cols=AP => raw (ML, DV, AP)
TIF_AXES = ("ML", "DV", "AP")
# Many atlas NRRD volumes are (AP, DV, ML); change if yours differ
NRRD_AXES = ("AP", "DV", "ML")
# ===============================================================



# ---------- Helpers ----------
def load_group(dir_path: str):
    """Load all *.csv under dir_path; require AP/ML/DV columns."""
    d = {}
    p = Path(dir_path)
    if not p.exists():
        return d
    for f in sorted(p.glob("*.csv")):
        df = pd.read_csv(f)
        for c in (AP_COL, ML_COL, DV_COL):
            if c not in df.columns:
                raise ValueError(f"{f} missing column {c}")
        d[f.stem] = df[[AP_COL, ML_COL, DV_COL]].copy()
    return d

def _reorder_to_apdvml(arr: np.ndarray, axes_spec):
    idx = (axes_spec.index("AP"), axes_spec.index("DV"), axes_spec.index("ML"))
    return np.moveaxis(arr, idx, (0, 1, 2))

def load_label_volume(path: str, fmt: str) -> np.ndarray:
    """Load integer label volume as uint32 array in (AP, DV, ML) order."""
    fmt = fmt.lower()
    if fmt in ("tif", "tiff"):
        import tifffile as tiff
        try:
            raw = tiff.memmap(path)   # lazy mmap
        except Exception:
            raw = tiff.imread(path)
        if raw.ndim == 4:
            raise ValueError("RGB TIF is not a label volume. Use single-channel label TIF or NRRD.")
        vol = _reorder_to_apdvml(np.asarray(raw), TIF_AXES)
    elif fmt == "nrrd":
        import nrrd
        raw, _ = nrrd.read(path)
        vol = _reorder_to_apdvml(np.asarray(raw), NRRD_AXES)
    else:
        raise ValueError("ANNOTATION_FORMAT must be 'tif' or 'nrrd'")
    if not np.issubdtype(vol.dtype, np.integer):
        vol = vol.astype(np.uint32)
    else:
        vol = vol.astype(np.uint32, copy=False)
    return vol

def make_index_bins(ap_len: int, thickness_um: float, res_um: int):
    step = max(1, int(round(thickness_um / res_um)))
    starts = np.arange(0, ap_len, step, dtype=int)
    ends   = np.clip(starts + step, 0, ap_len)
    mids   = np.clip(starts + step // 2, 0, ap_len - 1)
    return starts, ends, mids

# Reference for index ↔ µm naming (filtering uses indices only)
def idx_to_um(i: int) -> float:
    if BREGMA_AP_INDEX is None:
        return int(i) * RES_UM
    return (int(i) - BREGMA_AP_INDEX) * RES_UM + BREGMA_AP_UM

def points_to_ap_index(x_um_array: np.ndarray) -> np.ndarray:
    idx = np.floor((x_um_array) / RES_UM).astype(int)
    return idx

# Optional region acronyms
def load_acronym_map_from_csv(csv_path: str) -> dict[int, str]:
    df = pd.read_csv(csv_path)
    need = {"id", "acronym"}
    if not need.issubset(df.columns):
        raise ValueError("Structure CSV must include columns: id, acronym")
    return {int(r["id"]): str(r["acronym"]) for _, r in df.iterrows()}

ACRONYM_MAP: dict[int, str] = {}
if STRUCTURE_CSV:
    try:
        ACRONYM_MAP = load_acronym_map_from_csv(STRUCTURE_CSV)
    except Exception as e:
        print(f"[WARN] Failed to load structure tree, skipping labels: {e}")
        ACRONYM_MAP = {}

from skimage.measure import label as cc_label, regionprops
import matplotlib.patheffects as pe

def draw_region_acronyms_on_ax(lab2d: np.ndarray, ax,
                               acronym_map: dict[int, str],
                               min_area_px: int = 200,
                               max_labels: int = 80,
                               fontsize: int = 6,
                               color: str = "#222"):
    if not acronym_map:
        return
    uniq = np.unique(lab2d)
    uniq = uniq[uniq != 0]
    items = []
    for rid in uniq:
        mask = (lab2d == rid)
        area = int(mask.sum())
        if area < min_area_px:
            continue
        cc = cc_label(mask, connectivity=1)
        props = regionprops(cc)
        if not props:
            continue
        rp = max(props, key=lambda p: p.area)
        r, c = rp.centroid  # (row=dv, col=ml)
        acro = acronym_map.get(int(rid), str(rid))
        items.append((area, c, r, acro))
    items.sort(reverse=True, key=lambda t: t[0])
    for _, c, r, acro in items[:max_labels]:
        txt = ax.text(c, r, acro, fontsize=6, color="black",
                    ha="center", va="center", zorder=100)

        txt.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])

def save_svg_coronal_by_idx(
    annotation: np.ndarray,
    ap_idx: int,
    out_svg: Path,
    wt_points: Optional[pd.DataFrame] = None,
    ad_points: Optional[pd.DataFrame] = None,
):
    """One coronal slice at AP index; overlay WT/AD points (x=ML/RES, y=DV/RES)."""
    ap_len, dv_len, ml_len = annotation.shape
    ap_idx = max(0, min(ap_len - 1, int(ap_idx)))
    lab = annotation[ap_idx]  # (DV, ML)

    b2 = find_boundaries(lab, mode="thick")
    bpad = np.pad(b2.astype(np.float32), 1)
    contours = measure.find_contours(bpad, 0.5)

    fig = plt.figure(figsize=(ml_len / 72.0, dv_len / 72.0), dpi=72)
    ax = fig.add_axes([0, 0, 1, 1])
    
    if wt_points is not None and len(wt_points):
        ax.scatter(wt_points[ML_COL] / RES_UM, wt_points[DV_COL] / RES_UM,
                   s=DOT_SIZE, c=WT_COLOR, alpha=DOT_ALPHA, edgecolors="none", zorder=10)
    if ad_points is not None and len(ad_points):
        ax.scatter(ad_points[ML_COL] / RES_UM, ad_points[DV_COL] / RES_UM,
                   s=DOT_SIZE, c=AD_COLOR, alpha=DOT_ALPHA, edgecolors="none", zorder=10)

    for poly in contours:
        ml_px = poly[:, 1] - 1
        dv_px = poly[:, 0] - 1
        ax.plot(ml_px, dv_px, color=OUTLINE_COLOR, linewidth=OUTLINE_WIDTH, zorder=50)

    if ACRONYM_MAP:
        draw_region_acronyms_on_ax(lab, ax, ACRONYM_MAP,
                                   min_area_px=LABEL_MIN_AREA_PX,
                                   max_labels=LABEL_MAX_COUNT,
                                   fontsize=LABEL_FONTSIZE,
                                   color="#222")

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(0, ml_len)
    ax.set_ylim(dv_len, 0)   # DV increases downward
    ax.set_xticks([]); ax.set_yticks([]); ax.set_frame_on(False)

    fig.savefig(out_svg, format="svg", transparent=True, bbox_inches=None, pad_inches=0)
    plt.close(fig)
# ------------------------


def main():
    out_root = Path(OUT_DIR); out_root.mkdir(parents=True, exist_ok=True)

    # Load annotation -> (AP, DV, ML)
    annotation = load_label_volume(ANNOTATION_PATH, ANNOTATION_FORMAT)
    ap_len, dv_len, ml_len = annotation.shape
    print("annotation → (AP, DV, ML) =", annotation.shape, "dtype=", annotation.dtype)

    # Load CSV groups
    wt = load_group(WT_DIR)
    ad = load_group(AD_DIR)
    if not wt and not ad:
        print("[FAIL] No CSV files loaded"); return

    # WT / AD separate exports (index bins + window filter)
    for group_name, group in [("WT", wt), ("AD", ad)]:
        for th in THICKNESS_LIST:
            for sample, df in group.items():
                out_dir = Path(out_root) / f"{group_name}_single" / f"{sample}_th{int(th)}"
                out_dir.mkdir(parents=True, exist_ok=True)

                df_idx = df.copy()
                df_idx["ap_idx"] = points_to_ap_index(df_idx[AP_COL].values)
                df_idx["ap_idx"] = df_idx["ap_idx"].clip(0, ap_len - 1)

                lo_idx, hi_idx, mid_idx = make_index_bins(ap_len, th, RES_UM)
                for lo_i, hi_i, mid_i in zip(lo_idx, hi_idx, mid_idx):
                    mask = (df_idx["ap_idx"] >= lo_i) & (df_idx["ap_idx"] < hi_i)
                    sub = df_idx.loc[mask, [ML_COL, DV_COL]]
                    if (sub is None or sub.empty): continue


                    ap_mm = idx_to_um(mid_i) / 1000.0
                    svg_path = out_dir / f"{group_name}_{sample}_idx{mid_i:03d}_ap{ap_mm:+.2f}mm.svg"

                    if group_name == "WT":
                        save_svg_coronal_by_idx(annotation, mid_i, svg_path, wt_points=sub, ad_points=None)
                    else:
                        save_svg_coronal_by_idx(annotation, mid_i, svg_path, wt_points=None, ad_points=sub)

            print(f"[OK] {group_name} -> thickness {th} µm")

    # WT + AD merged (two colors)
    for th in THICKNESS_LIST:
        out_dir = Path(out_root) / f"WT_AD_combined_th{int(th)}"
        out_dir.mkdir(parents=True, exist_ok=True)

        wt_frames_idx, ad_frames_idx = [], []
        for d in wt.values():
            t = d[[AP_COL, ML_COL, DV_COL]].copy()
            t["ap_idx"] = points_to_ap_index(t[AP_COL].values).clip(0, ap_len - 1)
            wt_frames_idx.append(t)
        for d in ad.values():
            t = d[[AP_COL, ML_COL, DV_COL]].copy()
            t["ap_idx"] = points_to_ap_index(t[AP_COL].values).clip(0, ap_len - 1)
            ad_frames_idx.append(t)

        lo_idx, hi_idx, mid_idx = make_index_bins(ap_len, th, RES_UM)
        for lo_i, hi_i, mid_i in zip(lo_idx, hi_idx, mid_idx):
            wt_layer = [f[(f["ap_idx"] >= lo_i) & (f["ap_idx"] < hi_i)][[ML_COL, DV_COL]] for f in wt_frames_idx]
            ad_layer = [f[(f["ap_idx"] >= lo_i) & (f["ap_idx"] < hi_i)][[ML_COL, DV_COL]] for f in ad_frames_idx]
            wt_filtered = [x for x in wt_layer if (x is not None and not x.empty)]
            ad_filtered = [x for x in ad_layer if (x is not None and not x.empty)]

            wt_points = pd.concat(wt_filtered, ignore_index=True) if len(wt_filtered) > 0 else None
            ad_points = pd.concat(ad_filtered, ignore_index=True) if len(ad_filtered) > 0 else None
            if (wt_points is None or wt_points.empty) and (ad_points is None or ad_points.empty):continue
            ap_mm = idx_to_um(mid_i) / 1000.0
            svg_path = out_dir / f"WT_AD_idx{mid_i:03d}_ap{ap_mm:+.2f}mm.svg"
            save_svg_coronal_by_idx(annotation, mid_i, svg_path, wt_points=wt_points, ad_points=ad_points)

        print(f"[OK] WT+AD merged -> thickness {th} µm")

    print(f"[DONE] Output directory -> {Path(OUT_DIR).resolve()}")

if __name__ == "__main__":
    main()
