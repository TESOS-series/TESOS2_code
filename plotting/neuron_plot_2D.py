"""
Module Name: neuron_plot_2D
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Plot 2D SWC skeletons over atlas region contours on axial, sagittal, or coronal planes using
    matplotlib LineCollections and optional soma markers.

Functions:
    - load_swc, contour helpers, and plane projection utilities for batch figure export.

Usage:
    Edit paths and plane selection in ``__main__`` or import load/plot helpers.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

import os
from pathlib import Path
import pandas as pd

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle


# =========================
# SWC utils (no neurom)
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
    Keep exactly your old rule:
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


def swc_to_segments(swc: np.ndarray, plane: str):
    """
    Build 2D segments by connecting each node to its parent.
    """
    plane0, plane1 = get_plane_indices(plane)

    node_id = swc[:, 0].astype(int)
    parent_id = swc[:, 6].astype(int)

    # map: id -> row index
    idx = {int(i): k for k, i in enumerate(node_id)}

    segs = []
    for k in range(swc.shape[0]):
        p = parent_id[k]
        if p == -1:
            continue
        if p not in idx:
            continue
        k2 = idx[p]

        x1, y1 = swc[k, 2 + plane0], swc[k, 2 + plane1]
        x2, y2 = swc[k2, 2 + plane0], swc[k2, 2 + plane1]
        segs.append([(x1, y1), (x2, y2)])

    return np.asarray(segs, dtype=float)


def swc_soma_center(swc: np.ndarray):
    """
    Soma center = mean of type==1 nodes; fallback to first node xyz.
    """
    soma_mask = swc[:, 1].astype(int) == 1
    if np.any(soma_mask):
        xyz = swc[soma_mask, 2:5]
        center = xyz.mean(axis=0)
        r = float(np.max(swc[soma_mask, 5])) if swc[soma_mask, 5].size else 0.0
        return center, r
    return swc[0, 2:5].copy(), float(swc[0, 5])


# =========================
# Plotting (contour only)
# =========================
def plot_contour_background(ax, img_root: str, plane: str, alpha: float = 1.0):
    contour_path = os.path.join(img_root, "contour_25.npz")
    if not os.path.exists(contour_path):
        raise FileNotFoundError(f"Missing contour file: {contour_path}")

    img = np.load(contour_path)[plane]  # expects keys: 'zx','xy','zy'
    ax.imshow(img, cmap="gray_r", alpha=alpha)
    ax.set_ylim(ax.get_ylim()[::-1])  # keep same as your old script


def plot_swc(
    swc_path: str,
    ax=None,
    plane: str = "zx",
    color: str = "red",
    line_r: float = 1.2,
    soma_r: float = 3.0,
    soma_color: str = "black",
    alpha: float = 1.0,
):
    swc = load_swc(swc_path)
    segs = swc_to_segments(swc, plane=plane)

    if ax is None:
        fig, ax = plt.subplots()

    if segs.size > 0:
        lc = LineCollection(segs, colors=[color], linewidths=line_r, alpha=alpha, zorder=1)
        ax.add_collection(lc)

    center3d, _ = swc_soma_center(swc)
    p0, p1 = get_plane_indices(plane)
    soma_xy = (center3d[p0], center3d[p1])

    ax.add_patch(Circle(soma_xy, radius=soma_r, color=soma_color, alpha=alpha, zorder=10))
    return ax

def plot_swcs(
    swc_paths,
    outpath: str = None,
    plane: str = "zx",
    colors=None,
    show: bool = False,
    img_root: str = None,
    output_format: str = "png",
    axis: bool = False,
    contour_alpha: float = 1.0,
    soma_r: float = 3.0,
    soma_color: str = "black",
    line_r: float = 1.2,
    neuron_alpha: float = 1.0,
):
    """
    Plot MULTIPLE neurons in ONE figure (with contour background).
    """
    swc_paths = [str(p) for p in swc_paths]
    if colors is None:
        # default cycle
        colors = ["red"] * len(swc_paths)
    # if len(colors) < len(swc_paths):
    #     # repeat colors if not enough
    #     k = int(np.ceil(len(swc_paths) / len(colors)))
    #     colors = (colors * k)[: len(swc_paths)]

    fig, ax = plt.subplots()

    if img_root is None:
        img_root = os.path.dirname(os.path.abspath(__file__))

    # contour background ONLY
    plot_contour_background(ax, img_root=img_root, plane=plane, alpha=contour_alpha)

    for swc_path, c in zip(swc_paths, colors):
        plot_swc(
            swc_path,
            ax=ax,
            plane=plane,
            color=c,
            line_r=line_r,
            soma_r=soma_r,
            soma_color=soma_color,
            alpha=neuron_alpha,
        )

    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_ylim(ax.get_ylim()[::-1])
    if not axis:
        ax.axis("off")

    plt.tight_layout()

    if outpath:
        os.makedirs(os.path.dirname(outpath), exist_ok=True)
        if output_format.lower() == "png":
            fig.savefig(f"{outpath}.png", dpi=300, bbox_inches="tight")
        elif output_format.lower() == "svg":
            fig.savefig(f"{outpath}.svg", format="svg", bbox_inches="tight")
        else:
            raise ValueError("output_format must be 'png' or 'svg'")

    if show or (outpath is None):
        plt.show()

    plt.close(fig)


# =========================
# Example main
# =========================
if __name__ == "__main__":
    # Folder of input .swc files
    input_root = r"D:\DATA\002_Zhaohu\data\250208-4-m2-250328-1\swc_warp_25um"

    # Directory containing contour_25.npz (default: same folder as this script)
    img_root = os.path.dirname(os.path.abspath(__file__))
    
    soma_r = 1
    soma_color = "black"
    line_r = 0.3
    color = 'red'
    output_format = "svg"
    axis = False
    atlas_alpha = 0.5
    # ---- 1) Single-neuron plots ----
    for f_name in os.listdir(input_root):

        """
        Plane mapping:
        zx: axial
        xy: sagittal
        zy: coronal
        """

        # Simple top-down style projection per plane

        plot_swcs(
            [os.path.join(input_root, f_name)],
            img_root=img_root,
            colors=color,
            plane="zx",
            outpath=os.path.join(
                input_root + "_plot",
                "axial",
                f_name.replace(".swc", ""),
            ),
            soma_r=soma_r,
            soma_color=soma_color,
            line_r=line_r,
            contour_alpha=atlas_alpha,
            output_format=output_format,
        )
        plot_swcs(
            [os.path.join(input_root, f_name)],
            img_root=img_root,
            colors=color,
            plane="xy",
            outpath=os.path.join(
                input_root + "_plot",
                "sagittal",
                f_name.replace(".swc", ""),
            ),
            soma_r=soma_r,
            soma_color=soma_color,
            line_r=line_r,
            contour_alpha=atlas_alpha,
            output_format=output_format,
        )



    # # ---- 2) Multi-neuron panel (example, commented) ----
    # df = pd.read_csv(r"D:\DATA\002_Zhaohu\analysis_results\neuron\data\merged_with_soma_region_cleanID.csv")
    # output_root = r"D:\DATA\002_Zhaohu\analysis_results\neuron\neuron_visualization"
    # os.makedirs(output_root, exist_ok=True)
    
    # # Expected columns: Neuron ID, geno, final decision
    # id_col   = "Neuron_ID"
    # geno_col = "geno"
    # dec_col  = "final decision"
    # WT_COLOR = "#20B1AA"     # teal
    # AD_COLOR = "#EE7620"     # orange

    # # Build swc paths from table
    # df["swc"] = df[id_col].map(lambda x:  f"{input_root}/{x}.swc")

    # # Group lists
    # all_swc = df["swc"].tolist()

    # wt_swc  = df.loc[df[geno_col].eq("WT"),  "swc"].tolist()
    # fad_swc = df.loc[df[geno_col].eq("FAD"), "swc"].tolist()

    # wt_it = df.loc[df[geno_col].eq("WT")  & df[dec_col].eq("IT"), "swc"].tolist()
    # wt_pt = df.loc[df[geno_col].eq("WT")  & df[dec_col].eq("PT"), "swc"].tolist()
    # wt_ct = df.loc[df[geno_col].eq("WT")  & df[dec_col].eq("CT"), "swc"].tolist()

    # fad_it = df.loc[df[geno_col].eq("FAD") & df[dec_col].eq("IT"), "swc"].tolist()
    # fad_pt = df.loc[df[geno_col].eq("FAD") & df[dec_col].eq("PT"), "swc"].tolist()
    # fad_ct = df.loc[df[geno_col].eq("FAD") & df[dec_col].eq("CT"), "swc"].tolist()

    # # plot_swcs(
    # #     wt_swc + fad_swc,
    # #     img_root=img_root,
    # #     colors=[WT_COLOR] * len(wt_swc) + [AD_COLOR] * len(fad_swc),
    # #     plane="zx",
    # #     outpath=rf"{output_root}\all_neurons\axial",
    # #     soma_r=soma_r,
    # #     soma_color=soma_color,
    # #     line_r=line_r,
    # #     contour_alpha=atlas_alpha,
    # #     output_format=output_format,
    # # )
    # # plot_swcs(
    # #     wt_swc + fad_swc,
    # #     img_root=img_root,
    # #     colors=[WT_COLOR] * len(wt_swc) + [AD_COLOR] * len(fad_swc),
    # #     plane="xy",
    # #     outpath=rf"{output_root}\all_neurons\sagittal",
    # #     soma_r=soma_r,
    # #     soma_color=soma_color,
    # #     line_r=line_r,
    # #     contour_alpha=atlas_alpha,
    # #     output_format=output_format,
    # # )
    
    
    
    # # plot_swcs(
    # #     wt_swc,
    # #     img_root=img_root,
    # #     colors=[WT_COLOR] * len(wt_swc),
    # #     plane="zx",
    # #     outpath=rf"{output_root}\WT\axial",
    # #     soma_r=soma_r,
    # #     soma_color=soma_color,
    # #     line_r=line_r,
    # #     contour_alpha=atlas_alpha,
    # #     output_format=output_format,
    # # )
    # # plot_swcs(
    # #     wt_swc,
    # #     img_root=img_root,
    # #     colors=[WT_COLOR] * len(wt_swc),
    # #     plane="xy",
    # #     outpath=rf"{output_root}\WT\sagittal",
    # #     soma_r=soma_r,
    # #     soma_color=soma_color,
    # #     line_r=line_r,
    # #     contour_alpha=atlas_alpha,
    # #     output_format=output_format,
    # # )
    
    
    
    # plot_swcs(
    #     fad_swc,
    #     img_root=img_root,
    #     colors=[AD_COLOR] * len(fad_swc),
    #     plane="zx",
    #     outpath=rf"{output_root}\FAD\axial",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    # plot_swcs(
    #     fad_swc,
    #     img_root=img_root,
    #     colors=[AD_COLOR] * len(fad_swc),
    #     plane="xy",
    #     outpath=rf"{output_root}\FAD\sagittal",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    
    
    
    # plot_swcs(
    #     wt_it,
    #     img_root=img_root,
    #     colors=[WT_COLOR] * len(wt_it),
    #     plane="zx",
    #     outpath=rf"{output_root}\WT_IT\axial",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    # plot_swcs(
    #     wt_it,
    #     img_root=img_root,
    #     colors=[WT_COLOR] * len(wt_it),
    #     plane="xy",
    #     outpath=rf"{output_root}\WT_IT\sagittal",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    
    
    
    # plot_swcs(
    #     wt_ct,
    #     img_root=img_root,
    #     colors=[WT_COLOR] * len(wt_ct),
    #     plane="zx",
    #     outpath=rf"{output_root}\WT_CT\axial",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    # plot_swcs(
    #     wt_ct,
    #     img_root=img_root,
    #     colors=[WT_COLOR] * len(wt_ct),
    #     plane="xy",
    #     outpath=rf"{output_root}\WT_CT\sagittal",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    
    
    
    # plot_swcs(
    #     wt_pt,
    #     img_root=img_root,
    #     colors=[WT_COLOR] * len(wt_pt),
    #     plane="zx",
    #     outpath=rf"{output_root}\WT_PT\axial",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    # plot_swcs(
    #     wt_pt,
    #     img_root=img_root,
    #     colors=[WT_COLOR] * len(wt_pt),
    #     plane="xy",
    #     outpath=rf"{output_root}\WT_PT\sagittal",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    
    
    
    # plot_swcs(
    #     fad_it,
    #     img_root=img_root,
    #     colors=[AD_COLOR] * len(fad_it),
    #     plane="zx",
    #     outpath=rf"{output_root}\FAD_IT\axial",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    # plot_swcs(
    #     fad_it,
    #     img_root=img_root,
    #     colors=[AD_COLOR] * len(fad_it),
    #     plane="xy",
    #     outpath=rf"{output_root}\FAD_IT\sagittal",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    
    
    
    # plot_swcs(
    #     fad_ct,
    #     img_root=img_root,
    #     colors=[AD_COLOR] * len(fad_ct),
    #     plane="zx",
    #     outpath=rf"{output_root}\FAD_CT\axial",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    # plot_swcs(
    #     fad_ct,
    #     img_root=img_root,
    #     colors=[AD_COLOR] * len(fad_ct),
    #     plane="xy",
    #     outpath=rf"{output_root}\FAD_CT\sagittal",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    
    
    
    # plot_swcs(
    #     fad_pt,
    #     img_root=img_root,
    #     colors=[AD_COLOR] * len(fad_pt),
    #     plane="zx",
    #     outpath=rf"{output_root}\FAD_PT\axial",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
    # plot_swcs(
    #     fad_pt,
    #     img_root=img_root,
    #     colors=[AD_COLOR] * len(fad_pt),
    #     plane="xy",
    #     outpath=rf"{output_root}\FAD_PT\sagittal",
    #     soma_r=soma_r,
    #     soma_color=soma_color,
    #     line_r=line_r,
    #     contour_alpha=atlas_alpha,
    #     output_format=output_format,
    # )
