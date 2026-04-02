"""
Module Name: mirror_neuron
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Detect whether SWC z is in voxel index or micrometers, then mirror coordinates across the atlas
    midline to target left/right hemisphere for whole-brain registration workflows.

Functions:
    - _infer_swc_z_unit: Heuristic index vs µm for z coordinates.
    - check_and_transform_hemisphere: Apply mirroring and optional hemisphere auto-detection.

Usage:
    Import check_and_transform_hemisphere or run the script block with configured paths.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

import os

from swc_processing import anno_size, anno_space, read_swc, save_swc


def _infer_swc_z_unit(swc_z_max, anno_z_size):
    """
    Heuristic: whether SWC z looks like voxel indices (~[0, anno_z_size])
    or physical micrometers (~[0, anno_z_size * spacing]).
    """
    if swc_z_max <= anno_z_size * 1.5:
        return "index"
    return "um"


def check_and_transform_hemisphere(
    swc_data,
    to_hemi="left",  # 'left' | 'right' | 'keep' | 'auto'
    swc_space=25,    # µm per index step when z is in voxel units; ignored if z is already µm
    midline_z_um=((anno_size["z"] - 1) / 2) * anno_space["z"],
    max_z_um=(anno_size["z"] - 1) * anno_space["z"],
):
    """
    Mirror neuron across midline in z to target hemisphere.

    Supports:
      1) z as voxel index: convert with swc_space (µm per step) for midline test, mirror in index space
      2) z in micrometers: mirror directly in µm
    """

    soma_data = swc_data[swc_data["parent"] == -1]
    if soma_data.empty:
        print("[WARN] No soma/root node (parent == -1). Skip.")
        return swc_data, False

    z_max = float(swc_data["z"].max())
    z_unit = _infer_swc_z_unit(z_max, anno_size["z"])

    if z_unit == "index":
        if swc_space is None or swc_space <= 0:
            raise ValueError("swc_space must be a positive number when SWC z is index-based.")
        midline_z = midline_z_um / swc_space
        max_z = max_z_um / swc_space
    else:  # 'um'
        midline_z = midline_z_um
        max_z = max_z_um

    soma_z = float(soma_data.iloc[0]["z"])
    is_right = soma_z > midline_z

    if to_hemi in ("keep", "auto", None):
        return swc_data, False

    if to_hemi not in ("left", "right"):
        raise ValueError("to_hemi must be one of: 'left', 'right', 'keep', 'auto'")

    need_mirror = (to_hemi == "left" and is_right) or (to_hemi == "right" and (not is_right))

    if need_mirror:
        swc_data["z"] = max_z - swc_data["z"]

    return swc_data, need_mirror


if __name__ == "__main__":

    input_root = r"D:\DATA\002_Zhaohu\analysis_results\neuron\data\swc_warp_1um"
    output_root = r"D:\DATA\002_Zhaohu\analysis_results\neuron\data\swc_warp_1um_right"

    # Edit these
    to_hemi = "right"  # 'left' or 'right' or 'keep' or 'auto'
    swc_space = 1     # µm per z step if z is index; ignored if z is already µm

    os.makedirs(output_root, exist_ok=True)

    for f in os.listdir(input_root):
        if not f.endswith(".swc"):
            continue

        file_path = os.path.join(input_root, f)
        output_path = os.path.join(output_root, f)

        swc_data = read_swc(file_path)
        swc_data, need_mirror = check_and_transform_hemisphere(
            swc_data,
            to_hemi=to_hemi,
            swc_space=swc_space,
        )
        if need_mirror:
            print(f)
        save_swc(swc_data, output_path)
