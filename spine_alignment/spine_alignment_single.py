"""
Module Name: spine_alignment_single
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Pairwise alignment of confocal spine traces to reconstructed dendrite SWC: preprocessing, compartment
    splits, initial affine fit, Open3D point clouds, soma-weighted multi-scale ICP, and warped export paths.

Functions:
    - preprocessing, split_swc_single: Prepare and split inputs.
    - compute_affine_transform, icp_refine_multiscale, spine_alignment: Registration core.
    - df_to_pcd, prep, bbox_diag, helpers: Point-cloud utilities.

Usage:
    Set SAMPLE_NAME, NUMBER, START_LINE, and ROOT; run spine_alignment() from __main__.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

from swc_processing import read_swc, save_swc, scale_swc, scale_swc_r, extract_resolution, rebuild_swc_ids, correct_swc_types
import pandas as pd
import os
from glob import glob
import numpy as np
import open3d as o3d
import shutil

ROOT = r"D:\DATA\002_Zhaohu\data"

SAMPLE_NAME = '250428-1-250709'
NUMBER     = 5
START_LINE = 79
DISTS = [100, 60, 30, 12]
# DISTS = [100]

MOVE_DICT = {
    "250428_4_250805": ('y', 100),
    "250208_7_250616": ('y', 103)
    }

DADIAN_ROOT = f"{ROOT}/{SAMPLE_NAME}/dadian"
SPINE_ROOT = f"{ROOT}/{SAMPLE_NAME}/SPINE"
SWC_ROOT = f"{ROOT}/{SAMPLE_NAME}/SWC"
FOR_SPINE_ROOT = f"{ROOT}/{SAMPLE_NAME}/for_spine"

SPINE_ORI_1UM_ROOT = f"{ROOT}/{SAMPLE_NAME}/spine_ori_1um"
SPINE_ORI_1UM_SPLIT_ROOT = f"{ROOT}/{SAMPLE_NAME}/spine_ori_1um_split"

SWC_1UM_ROOT = f"{ROOT}/{SAMPLE_NAME}/swc_1um"
SWC_1UM_SPLIT_ROOT = f"{ROOT}/{SAMPLE_NAME}/swc_1um_split"

SPINE_1UM_ROOT = f"{ROOT}/{SAMPLE_NAME}/spine_1um"
SPINE_1UM_SPLIT_ROOT = f"{ROOT}/{SAMPLE_NAME}/spine_1um_split"

SPINE_25UM_ROOT = f"{ROOT}/{SAMPLE_NAME}/spine_25um"
SWC_25UM_ROOT = f"{ROOT}/{SAMPLE_NAME}/swc_25um"


def preprocessing():
    """Crop, scale to 1 µm, and export intermediate paths for alignment."""
    confocal = glob(f"{DADIAN_ROOT}/*-{NUMBER}_dendrite.swc")[0]
    ori = glob(f"{DADIAN_ROOT}/*-{NUMBER}_neuron_dendrite.swc")[0]
    # confocal = glob(f"{DADIAN_ROOT}/*-{NUMBER}-confocal.swc")[0]
    # ori = glob(f"{DADIAN_ROOT}/*-{NUMBER}.swc")[0]

    scale_confocal = extract_resolution(confocal.replace(".swc", ".lyp"))
    scale_ori = extract_resolution(ori.replace(".swc", ".lyp"))

    # scale_confocal = [1,1,1]
    # scale_ori = [1,1,1]

    swc_confocal = read_swc(confocal)
    swc_ori = read_swc(ori)
    
    spine = swc_confocal.iloc[:-START_LINE]
    swc = swc_ori.iloc[:-START_LINE]
    
    os.makedirs(SPINE_ROOT, exist_ok=True)
    os.makedirs(SWC_ROOT, exist_ok=True)
    save_swc(spine, f"{SPINE_ROOT}/{os.path.basename(confocal)}")
    save_swc(swc, f"{SWC_ROOT}/{os.path.basename(ori)}")
    
    shutil.copy(confocal.replace(".swc", ".lyp"), SPINE_ROOT)
    shutil.copy(ori.replace(".swc", ".lyp"), SWC_ROOT)
    
    confocal_1um = scale_swc(swc_confocal, scale_factor=scale_confocal)
    ori_1um = scale_swc(swc_ori, scale_factor=scale_ori)
    
    confocal_cut = pd.concat([confocal_1um.head(1), confocal_1um.tail(START_LINE)])
    ori_cut = pd.concat([ori_1um.head(1), ori_1um.tail(START_LINE)])
    os.makedirs(FOR_SPINE_ROOT, exist_ok=True)
    save_swc(confocal_cut, f"{FOR_SPINE_ROOT}/{NUMBER}-confocal.swc", ori_swc=True)
    save_swc(ori_cut, f"{FOR_SPINE_ROOT}/{NUMBER}.swc", ori_swc=True)

    spine_ori_1um = confocal_1um.iloc[:-START_LINE]
    swc_1um = ori_1um.iloc[:-START_LINE]

    spine_ori_1um = rebuild_swc_ids(spine_ori_1um)
    swc_1um = rebuild_swc_ids(swc_1um)
    
    os.makedirs(SPINE_ORI_1UM_ROOT, exist_ok=True)
    os.makedirs(SWC_1UM_ROOT, exist_ok=True)
    save_swc(spine_ori_1um, f"{SPINE_ORI_1UM_ROOT}/{NUMBER}.swc")
    save_swc(swc_1um, f"{SWC_1UM_ROOT}/{NUMBER}.swc")

def split_swc_single(file_path, output_path):
    # Read the SWC file into a DataFrame
    swc_data = read_swc(file_path)
    
    # Split SWC data into soma, axon, and dendrite components
    soma = swc_data[swc_data["type"] == 1].copy()  # Soma (cell body) data
    swc_axon = swc_data[(swc_data["type"] == 1) | (swc_data["type"] == 2)].copy() # Soma and axon data
    swc_dendrite = swc_data[(swc_data["type"] == 1) | (swc_data["type"] == 3) | (swc_data["type"] == 4)].copy()  # Soma and dendrite data
    swc_spine = swc_data[(swc_data["type"] == 1) | (swc_data["type"] == 0)].copy()  # Soma and dendrite data
    
    # Save each component as an individual SWC file
    soma_path = output_path.replace(".swc", "_soma.swc")
    
    soma = rebuild_swc_ids(soma)  # Processed soma data
    save_swc(soma, soma_path)
    if not swc_axon[swc_axon["type"] == 2].empty:
        axon_path = output_path.replace(".swc", "_axon.swc")
        swc_axon = rebuild_swc_ids(swc_axon)
        save_swc(swc_axon, axon_path)
    if not swc_dendrite[(swc_dendrite["type"] == 3) | (swc_dendrite["type"] == 4)].empty:
        dendrite_path = output_path.replace(".swc", "_dendrite.swc")
        swc_dendrite = rebuild_swc_ids(swc_dendrite)
        save_swc(swc_dendrite, dendrite_path)
    if not swc_spine[swc_spine["type"] == 0].empty:
        spine_path = output_path.replace(".swc", "_spine.swc")
        swc_spine = rebuild_swc_ids(swc_spine)
        save_swc(swc_spine, spine_path)
# ===== Affine helpers =====
def compute_affine_transform(A, B):
    A_aug = np.hstack([A, np.ones((A.shape[0], 1))])
    X, _, _, _ = np.linalg.lstsq(A_aug, B, rcond=None)  # (4,3)
    A3 = X[:3, :].T
    t  = X[3]
    return A3, t

def to_T(R_or_A, t):
    T = np.eye(4)
    T[:3, :3] = R_or_A
    T[:3, 3]  = t
    return T

def apply_T_to_df(df, T):
    xyz  = df[['x','y','z']].values
    homo = np.hstack([xyz, np.ones((len(xyz),1))])
    df[['x','y','z']] = (homo @ T.T)[:, :3]
    return df

# ===== SWC / Open3D helpers =====
def df_to_pcd(df):
    p = o3d.geometry.PointCloud()
    pts = df[['x','y','z']].values.astype(np.float64)
    p.points = o3d.utility.Vector3dVector(pts)
    return p

def pcd_copy(p):
    n = len(p.points)
    return p.select_by_index(list(range(n)), invert=False)

def prep(pcd, voxel):
    q = pcd.voxel_down_sample(max(voxel, 1e-6))
    if len(q.points) == 0:
        q = pcd_copy(pcd)
    radius = max(voxel * 3.0, 1e-6)
    q.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=50))
    return q

def bbox_diag(p):
    ext = np.asarray(p.get_axis_aligned_bounding_box().get_extent())
    return float(np.linalg.norm(ext))

def get_soma_center(df):
    # Prefer parent == -1, else first type in {1,0}
    soma = df[df.get('parent', -2) == -1]
    if len(soma) == 0 and 'type' in df.columns:
        soma = df[df['type'].isin([1, 0])]
    if len(soma) == 0:
        return None
    row = soma.iloc[0]
    return np.array([row['x'], row['y'], row['z']], dtype=float)

def pcd_apply_T_to_point(pt3, T):
    v = np.array([pt3[0], pt3[1], pt3[2], 1.0], dtype=float)
    return (T @ v)[:3]

def apply_soma_weight_to_pcd(pcd, center, radius, repeat_k):
    """Duplicate points (and normals) within radius of center for ICP weighting."""
    if center is None or repeat_k <= 1 or radius <= 0:
        return pcd
    pts = np.asarray(pcd.points)
    if pts.size == 0:
        return pcd
    d = np.linalg.norm(pts - center[None, :], axis=1)
    mask = d <= radius
    if not np.any(mask):
        return pcd
    sel_pts = pts[mask]
    # duplicate normals when present
    has_normals = len(pcd.normals) == len(pts)
    if has_normals:
        nrm = np.asarray(pcd.normals)
        sel_nrm = nrm[mask]
    # append repeated samples
    rep = repeat_k - 1
    extra_pts = np.repeat(sel_pts, rep, axis=0)
    all_pts = np.vstack([pts, extra_pts])
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(all_pts)
    if has_normals:
        extra_nrm = np.repeat(sel_nrm, rep, axis=0)
        all_nrm = np.vstack([nrm, extra_nrm])
        out.normals = o3d.utility.Vector3dVector(all_nrm)
    return out

# ===== Multi-scale ICP with soma weighting =====
def icp_refine_multiscale(src_pcd, tgt_pcd, dists=[100, 60, 30, 12], T_init=np.eye(4),
                          src_soma=None, tgt_soma=None,
                          soma_radius=60.0, soma_repeat=3):
    # Default distance schedule: 100→60→30→12 µm
    voxels = [d*0.5   for d in dists]
    T = T_init.copy()
    for i, (dist, vox) in enumerate(zip(dists, voxels)):
        s = pcd_copy(src_pcd); s.transform(T.copy()); s = prep(s, vox)
        t = prep(pcd_copy(tgt_pcd), vox)

        if src_soma is not None:
            # Source cloud already under T; transform soma into current frame
            src_center_layer = pcd_apply_T_to_point(src_soma, T)
        else:
            src_center_layer = None
        s = apply_soma_weight_to_pcd(s, src_center_layer, soma_radius, soma_repeat)
        t = apply_soma_weight_to_pcd(t, tgt_soma,       soma_radius, soma_repeat)

        if i <= 1:
            est = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=False)
        else:
            est = o3d.pipelines.registration.TransformationEstimationPointToPlane()
        crit = o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=1e-7, relative_rmse=1e-7, max_iteration=80
        )
        res = o3d.pipelines.registration.registration_icp(
            s, t,
            max_correspondence_distance=dist, init=np.eye(4),
            estimation_method=est, criteria=crit
        )
        T = res.transformation @ T
    return T  # cumulative from init

def spine_alignment(soma_radius=60.0, soma_repeat=3):
    # 1) Manual affine from paired landmarks
    confocal_df = read_swc(f"{FOR_SPINE_ROOT}/{NUMBER}-confocal.swc")
    swc_df      = read_swc(f"{FOR_SPINE_ROOT}/{NUMBER}.swc")
    A = confocal_df[['x','y','z']].values
    B = swc_df[['x','y','z']].values
    A3, t = compute_affine_transform(A, B)
    T_manual = to_T(A3, t)
    
    # 2) Per-dendrite ICP + soma weighting
    src_df = read_swc(f"{SPINE_ORI_1UM_SPLIT_ROOT}/{NUMBER}_dendrite.swc")
    tgt_df = read_swc(f"{SWC_1UM_SPLIT_ROOT}/{NUMBER}_dendrite.swc")

    # Soma centers: target from tgt_df; source from full morphology when available
    src_soma = get_soma_center(src_df)
    tgt_soma = get_soma_center(tgt_df)

    # Apply manual affine to source dataframe
    src_df_aff = apply_T_to_df(src_df.copy(), T_manual)

    src_pcd = df_to_pcd(src_df_aff)
    tgt_pcd = df_to_pcd(tgt_df)

    # ICP delta on top of T_manual; src_soma is in original coords (multiplied inside icp_refine)
    T_delta = icp_refine_multiscale(
        src_pcd, tgt_pcd, dists=DISTS, T_init=np.eye(4),
        src_soma=src_soma, tgt_soma=tgt_soma,
        soma_radius=soma_radius, soma_repeat=soma_repeat
    )

    T_final = T_delta @ T_manual
    print(f"[{SPINE_ORI_1UM_SPLIT_ROOT}/{NUMBER}_dendrite.swc] aligned (soma weight r={soma_radius}, k={soma_repeat}).")

    # Save aligned dendrite (debug)
    save_swc(apply_T_to_df(src_df.copy(), T_final), f"{SPINE_ORI_1UM_SPLIT_ROOT}/{NUMBER}_dendrite_aligned.swc")

    # Apply final transform to full spine trace
    real_spine = read_swc(f"{SPINE_ORI_1UM_ROOT}/{NUMBER}.swc")
    real_spine = apply_T_to_df(real_spine, T_final)
    output_path = f"{SPINE_1UM_ROOT}/{NUMBER}.swc"
    os.makedirs(SPINE_1UM_ROOT, exist_ok=True)
    save_swc(real_spine, output_path)

if __name__ == "__main__":
    preprocessing()

    os.makedirs(SPINE_ORI_1UM_SPLIT_ROOT, exist_ok=True)
    os.makedirs(SWC_1UM_SPLIT_ROOT, exist_ok=True)
    split_swc_single(f"{SPINE_ORI_1UM_ROOT}/{NUMBER}.swc", f"{SPINE_ORI_1UM_SPLIT_ROOT}/{NUMBER}.swc")
    split_swc_single(f"{SWC_1UM_ROOT}/{NUMBER}.swc", f"{SWC_1UM_SPLIT_ROOT}/{NUMBER}.swc")
    
    spine_alignment()
    
    os.makedirs(SPINE_1UM_SPLIT_ROOT, exist_ok=True)
    split_swc_single(f"{SPINE_1UM_ROOT}/{NUMBER}.swc", f"{SPINE_1UM_SPLIT_ROOT}/{NUMBER}.swc")
    
    os.makedirs(SPINE_25UM_ROOT, exist_ok=True)
    swc_data = read_swc(f"{SPINE_1UM_ROOT}/{NUMBER}.swc")
    swc_data = scale_swc(swc_data, scale_factor=1/25)
    swc_data = scale_swc_r(swc_data, scale_factor=1/25)
    swc_data = correct_swc_types(swc_data)
    if SAMPLE_NAME in MOVE_DICT.keys():
        print(SAMPLE_NAME, MOVE_DICT[SAMPLE_NAME])
        swc_data[[MOVE_DICT[SAMPLE_NAME][0]]] -= MOVE_DICT[SAMPLE_NAME][1]
    save_swc(swc_data, f"{SPINE_25UM_ROOT}/{NUMBER}.swc")
    
    os.makedirs(SWC_25UM_ROOT, exist_ok=True)
    swc_data = read_swc(f"{SWC_1UM_ROOT}/{NUMBER}.swc")
    swc_data = scale_swc(swc_data, scale_factor=1/25)
    swc_data = scale_swc_r(swc_data, scale_factor=1/5)
    swc_data = correct_swc_types(swc_data)
    if SAMPLE_NAME in MOVE_DICT.keys():
        print(SAMPLE_NAME, MOVE_DICT[SAMPLE_NAME])
        swc_data[[MOVE_DICT[SAMPLE_NAME][0]]] -= MOVE_DICT[SAMPLE_NAME][1]
    save_swc(swc_data, f"{SWC_25UM_ROOT}/{NUMBER}.swc")