#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Module Name: retro_3D_visualization
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    3D scatter plots of WT vs AD retrograde points in selected amygdala/ILM panels with region meshes:
    filter CSVs by level_6 acronym and left/right, overlay points on OBJ meshes in vedo.

Functions:
    - Data loading, filtering, and panel plotting helpers for multi-region comparison figures.

Usage:
    Set WT_DIR, AD_DIR, MESH_* paths, colors, and OUTPUT_FRMAT; requires numpy, pandas, vedo.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

import os, glob
import numpy as np
import pandas as pd
from vedo import Plotter, Points, load as vload, Mesh, Text2D, Axes

# ========= Paths =========
WT_DIR = r"D:\DATA\002_Zhaohu\analysis_results\retro\data\WT"           # WT CSV folder
AD_DIR = r"D:\DATA\002_Zhaohu\analysis_results\retro\data\FAD"
OUT_DIR = r"D:\DATA\002_Zhaohu\analysis_results\retro\3region_plots"
OUTPUT_FRMAT = "png"   # png/svg

MESH_ROOT   = "path/to/root_997.obj"
MESH_BLAa_L = "path/to/BLAa_303_L.obj"   # or .ply, etc.
MESH_BLAp_R = "path/to/BLAp_311_R.obj"
MESH_ILM_R  = "path/to/ILM_51_R.obj"

# Display parameters
WT_COLOR = "#20B1AA"     # teal
AD_COLOR = "#EE7620"     # orange
POINT_SIZE = 8
MESH_ALPHA = 0.2
SCALE = 10

if OUTPUT_FRMAT == 'png':
    POINT_SIZE *= SCALE

# Panels: title, level_6 filter, LR filter, region mesh path
PANELS = [
    
    ("Left_BLAa",  "BLAa", "Left",  MESH_BLAa_L),
    ("Right_BLAp", "BLAp", "Right", MESH_BLAp_R),
    ("Right_ILM",  "ILM",  "Right", MESH_ILM_R),
]

def load_dir(folder: str) -> pd.DataFrame:
    """Concatenate all CSV files in folder with required columns."""
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        return pd.DataFrame(columns=["x","y","z","level_6","LR"])
    dfs = [pd.read_csv(f, usecols=["x","y","z","level_6","LR"]) for f in files]
    return pd.concat(dfs, ignore_index=True)

def filter_xyz(df: pd.DataFrame, level6_value: str, lr_value: str):
    sel = (df["level_6"].astype(str).str.lower() == level6_value.lower()) & \
          (df["LR"].astype(str).str.lower() == lr_value.lower())
    sub = df.loc[sel, ["x","y","z"]]
    return sub.to_numpy(float)

def load_mesh(path: str):
    """Load OBJ/PLY as vedo Mesh; some loaders return a list."""
    m = vload(path)
    if isinstance(m, list) and len(m):
        m = m[0]
    return m if isinstance(m, Mesh) else None

def lock_view_direction(pl, view='axial', orthographic=True):
    """
    Fix camera look/up after resetcam. Convention: AP→+x, DV→+y, ML→+z.
    - axial: look from +y toward origin, up +z
    - sagittal: from +x, up +y
    - coronal: from +z, up +y
    """
    dirs = {
        'axial':    ((0, -1, 0), (-1, 0, 0)),  # (look_from_dir, up)
        'sagittal': ((0, 0, -1), (0, -1, 0)),
        'coronal':  ((1, 0, 0), (0, -1, 0)),
        'iso':      ((-1, -1, -1), (0, -1, 0)),  # oblique
    }
    look_dir, up = dirs[view]
    cam = pl.camera
    if orthographic:
        cam.SetParallelProjection(True)

    pl.render()

    lx, ly, lz = look_dir
    foc = cam.GetFocalPoint()
    dist = cam.GetDistance()

    pos = (foc[0] + lx*dist, foc[1] + ly*dist, foc[2] + lz*dist)

    cam.SetPosition(*pos)
    cam.SetViewUp(*up)
    cam.OrthogonalizeViewUp()
    cam.SetParallelScale(cam.GetParallelScale() * 0.9)

    pl.renderer.ResetCameraClippingRange()
    cam.Modified()
    pl.render()
    
def main():
    wt = load_dir(WT_DIR)
    ad = load_dir(AD_DIR)

    for title, lvl6, lr, mesh_path in PANELS:
        windows = []
        out_root = OUT_DIR
        os.makedirs(out_root, exist_ok=True)
        
        objs = []

        mesh = load_mesh(mesh_path)
        root = load_mesh(MESH_ROOT)
        
        plt = Plotter(title=title)
        
        plt.show([root.c("white").opacity(MESH_ALPHA), mesh.clone().c("red")], resetcam=True, interactive=False)
        # plt.show([root.c("white").silhouette().opacity(MESH_ALPHA),mesh.clone().silhouette().c("red")], resetcam=True, interactive=False)
        lock_view_direction(plt, view='iso') 
        windows.append(plt)
        plt.screenshot(os.path.join(out_root, f"{title}_mesh.{OUTPUT_FRMAT}"), scale=10)


        if mesh is not None:
            mesh.c("white").opacity(MESH_ALPHA).legend("Region")
            objs.append(mesh)

        wt_pts = filter_xyz(wt, lvl6, lr)
        ad_pts = filter_xyz(ad, lvl6, lr)
        
        wt_pts = mesh.inside_points(wt_pts).vertices if mesh is not None and len(wt_pts) else wt_pts
        ad_pts = mesh.inside_points(ad_pts).vertices if mesh is not None and len(ad_pts) else ad_pts

        if len(wt_pts):
            objs.append(Points(wt_pts, r=POINT_SIZE).c(WT_COLOR).legend("WT"))
        if len(ad_pts):
            objs.append(Points(ad_pts, r=POINT_SIZE).c(AD_COLOR).legend("AD"))

        plt = Plotter(title=title)
        # plt.add(Text2D(f"{title}_coronal", pos="top-left", s=0.9, c="black"))
        plt.show(*objs, resetcam=True, interactive=False)
        lock_view_direction(plt, view='coronal') 
        windows.append(plt)
        plt.screenshot(os.path.join(out_root, f"{title}_coronal.{OUTPUT_FRMAT}"), scale=10)

        
        plt = Plotter(title=title)
        # plt.add(Text2D(f"{title}_sagittal", pos="top-left", s=0.9, c="black"))
        plt.show(*objs, resetcam=True, interactive=False)
        lock_view_direction(plt, view='sagittal') 
        windows.append(plt)
        plt.screenshot(os.path.join(out_root, f"{title}_sagittal.{OUTPUT_FRMAT}"), scale=10)

        
        plt = Plotter(title=title)
        # plt.add(Text2D(f"{title}_axial", pos="top-left", s=0.9, c="black"))
        plt.show(*objs, resetcam=True, interactive=False)
        lock_view_direction(plt, view='axial') 
        windows.append(plt)
        plt.screenshot(os.path.join(out_root, f"{title}_axial.{OUTPUT_FRMAT}"), scale=10)

    # Optional: interactive mode
    # for w in windows:
    #     w.interactive()
    #     w.close()

if __name__ == "__main__":
    main()  