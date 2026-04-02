"""
Module Name: neuron_terminal_region_plot
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Plot axon/dendrite terminal paths per target region on 2D atlas slices: load SWC and annotated CSV
    region tables, draw contours, and overlay terminal segments with optional smoothing.

Functions:
    - load_swc, get_plane_indices, load_annotated_csv: I/O and plane mapping.
    - plot_contour_background, plot_terminal_paths_in_region_csv: Matplotlib rendering.

Usage:
    Configure roots and region column in ``__main__``; run to export figures per region.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

import os
from pathlib import Path
import csv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.ndimage import gaussian_filter

# =========================
# SWC/CSV utils (no neurom)
# =========================
def load_swc(swc_path: str) -> np.ndarray:
    """
    Return Nx7 float array: [n, type, x, y, z, r, parent]
    Ignores comments/blank lines.
    """
    rows = []
    with open(swc_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 7:
                continue
            rows.append([float(x) for x in parts[:7]])
    if not rows:
        raise RuntimeError(f"Empty/invalid SWC: {swc_path}")
    return np.asarray(rows, dtype=float)


def get_plane_indices(plane: str):
    """
    Keep the same rule as neuron_plot_2D.py:
    zx: axial
    xy: sagittal
    zy: coronal
    """
    plane = plane.lower()
    if plane == "zx":
        return 2, 0  # z-x
    if plane == "xy":
        return 0, 1  # x-y
    if plane == "zy":
        return 2, 1  # z-y
    raise ValueError("plane must be one of: 'zx', 'xy', 'zy'")


# =========================
# Annotated CSV utils
# =========================
def load_annotated_csv(csv_path: str, region_col: str = "region_LR") -> dict:
    df = pd.read_csv(csv_path)
    need = {"n", "type", "parent", "x", "y", "z", region_col}
    missing = need.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in annotated CSV: {sorted(missing)}")

    node_id = df["n"].astype(int).to_numpy()
    type = df["type"].astype(int).to_numpy()
    parent_id = df["parent"].astype(int).to_numpy()
    coords = df[["x", "y", "z"]].to_numpy(dtype=float)
    coords /= 25.0  # convert from 25um to 1um
    regions = df[region_col].astype(str).to_numpy()
    return {
        "node_id": node_id,
        "type": type,
        "parent_id": parent_id,
        "coords": coords,
        "regions": regions,
    }


# =========================
# Plotting
# =========================
def plot_contour_background(
    ax,
    contour_path: str,
    plane: str,
    alpha: float = 1.0,
    mode: str = "outline",
    outline_color: str = "black",
    outline_lw: float = 0.5,
    outline_alpha: float = 1,
    mask_threshold: float = 0.0,
):
    if not os.path.exists(contour_path):
        raise FileNotFoundError(f"Missing contour file: {contour_path}")
    img = np.load(contour_path)[plane]  # expects keys: 'zx','xy','zy'
    mode = mode.lower().strip()
    if mode not in {"image", "outline", "both"}:
        raise ValueError("mode must be one of: 'image', 'outline', 'both'")
    if mode in {"image", "both"}:
        ax.imshow(img, cmap="gray_r", alpha=alpha)
    if mode in {"outline", "both"}:
        mask = img > mask_threshold
        mask = gaussian_filter(mask.astype(float), sigma=1.8) 
        if np.any(mask):
            ax.contour(
                mask.astype(float),
                levels=[0.5],
                colors=[outline_color],
                linewidths=outline_lw,
                alpha=outline_alpha,
            )
    if mode in {"image", "both"}:
        ax.set_ylim(ax.get_ylim()[::-1])

# def plot_contour_background(ax, contour_path: str, plane: str, alpha: float = 1.0):
#     if not os.path.exists(contour_path):
#         raise FileNotFoundError(f"Missing contour file: {contour_path}")
#     img = np.load(contour_path)[plane]  # expects keys: 'zx','xy','zy'
#     ax.imshow(img, cmap="gray_r", alpha=alpha)
#     ax.set_ylim(ax.get_ylim()[::-1])



def plot_terminal_paths_in_region_csv(
    csv_path: str,
    target_regions,
    region_col: str = "region_LR",
    plane: str = "zx",
    color: str = "red",
    line_r: float = 1.2,
    terminal_r: float = 2.0,
    terminal_color: str = "black",
    alpha: float = 1.0,
    ax=None,
    draw: bool = True,
    return_terminal_count: bool = False,
):
    data = load_annotated_csv(csv_path, region_col=region_col)
    node_id = data["node_id"]
    parent_id = data["parent_id"]
    coords = data["coords"]
    regions = data["regions"]
    idx_map = {int(i): k for k, i in enumerate(node_id)}

    # child count to find terminals
    child_count = np.zeros(node_id.shape[0], dtype=int)
    for k in range(node_id.shape[0]):
        p = parent_id[k]
        if p == -1:
            continue
        if p not in idx_map:
            continue
        child_count[idx_map[p]] += 1
    terminal_idx = np.where(child_count == 0)[0]

    # region membership per node (string match, case-insensitive)
    region_set = {str(r).strip().lower() for r in target_regions if str(r).strip()}
    target_mask = np.array([str(r).strip().lower() in region_set for r in regions], dtype=bool)
    axon_mask = data["type"] == 2
    eligible_mask = target_mask & axon_mask
    # collect segments and terminals
    p0, p1 = get_plane_indices(plane)
    segs = []
    term_pts = []
    for t in terminal_idx:
        if not eligible_mask[t]:
            continue
        term_pts.append((coords[t, p0], coords[t, p1]))
        curr = t
        while True:
            pid = parent_id[curr]
            if pid == -1 or pid not in idx_map:
                break
            pidx = idx_map[pid]
            if not eligible_mask[pidx]:
                break
            x1, y1 = coords[curr, p0], coords[curr, p1]
            x2, y2 = coords[pidx, p0], coords[pidx, p1]
            segs.append([(x1, y1), (x2, y2)])
            curr = pidx

    if not draw:
        return len(term_pts) if return_terminal_count else None

    if ax is None:
        fig, ax = plt.subplots()

    if len(segs) > 0:
        lc = LineCollection(np.asarray(segs, dtype=float), colors=[color], linewidths=line_r, alpha=alpha, zorder=1)
        ax.add_collection(lc)

    if term_pts:
        xs = [p[0] for p in term_pts]
        ys = [p[1] for p in term_pts]
        ax.scatter(xs, ys, s=terminal_r, edgecolors='none',c=terminal_color, alpha=alpha, zorder=10)

    if return_terminal_count:
        return ax, len(term_pts)
    return ax


# =========================
# Example main
# =========================
if __name__ == "__main__":
    # Input
    
    csv_root = r"D:\DATA\002_Zhaohu\data\250208-4-m2-250328-1\swc_warp_1um_annotated"
    for f in os.listdir(csv_root):
        if not f.endswith(".csv"):
            continue
        CSV_PATH = os.path.join(csv_root, f)
        REGION_COL = "region_LR"
        for region in ["CP_L", "FRP5_L", "FRP5_R", "FRP6a_R", "MOs1_L", "MOs2&3_L", "MOs2&3_R", "MOs5_L", "MOs5_R", "MOs6a_L", "ORBL5_L", "PIR_L"]:

            # Target region(s): match values in REGION_COL (case-insensitive)
            TARGET_REGIONS = [region]

            for plane in ["zx", "xy", "zy"]:
                # Plot settings
                PLANE = plane  # "zx" axial, "xy" sagittal, "zy" coronal
                COLOR = "red"
                LINE_R = 0.3
                TERMINAL_R = 1.0
                TERMINAL_COLOR = "black"
                ATLAS_ALPHA = 0.5
                AXIS = False
                OUTPUT_PATH = rf"D:\DATA\002_Zhaohu\analysis_results\neuron\terminal_paths_in_region_plots\with_contour\{Path(CSV_PATH).stem}"
                CONTOUR_PATH = rf"D:\DATA\002_Zhaohu\plotting\region_contours\{TARGET_REGIONS[0].lower()}.npz"

                terminal_count = plot_terminal_paths_in_region_csv(
                    CSV_PATH,
                    target_regions=TARGET_REGIONS,
                    region_col=REGION_COL,
                    plane=PLANE,
                    color=COLOR,
                    line_r=LINE_R,
                    terminal_r=TERMINAL_R,
                    terminal_color=TERMINAL_COLOR,
                    alpha=1.0,
                    draw=False,
                    return_terminal_count=True,
                )
                if terminal_count == 0:
                    continue

                # Plot
                fig, ax = plt.subplots()
                plot_contour_background(ax, contour_path=CONTOUR_PATH, plane=PLANE, alpha=ATLAS_ALPHA)

                plot_terminal_paths_in_region_csv(
                    CSV_PATH,
                    target_regions=TARGET_REGIONS,
                    region_col=REGION_COL,
                    plane=PLANE,
                    color=COLOR,
                    line_r=LINE_R,
                    terminal_r=TERMINAL_R,
                    terminal_color=TERMINAL_COLOR,
                    alpha=1.0,
                    ax=ax,
                )

                ax.autoscale()
                ax.set_aspect("equal")
                ax.set_ylim(ax.get_ylim()[::-1])
                if not AXIS:
                    ax.axis("off")

                plt.tight_layout()

                if OUTPUT_PATH:
                    os.makedirs(OUTPUT_PATH, exist_ok=True)
                    if PLANE == "zx":
                        out_file = os.path.join(OUTPUT_PATH, f"{TARGET_REGIONS[0].lower()}_axial.svg")
                    elif PLANE == "xy":
                        out_file = os.path.join(OUTPUT_PATH, f"{TARGET_REGIONS[0].lower()}_sagittal.svg")
                    elif PLANE == "zy": 
                        out_file = os.path.join(OUTPUT_PATH, f"{TARGET_REGIONS[0].lower()}_coronal.svg")
                    else:
                        raise ValueError("Invalid PLANE value.")
                    
                    fig.savefig(out_file, format="svg", bbox_inches="tight")
                else:
                    plt.show()

                plt.close(fig)
        # break
