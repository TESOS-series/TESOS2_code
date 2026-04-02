"""
Module Name: split_orders
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Split annotated SWC CSVs by branch_level (and optionally by SWC type) into separate SWC files
    per order for downstream analysis.

Functions:
    - _safe_name: Sanitize folder/file name tokens.
    - split_swc: Groupby branch_level (and type) and export rebuilt SWCs.

Usage:
    Point input_root and output_root at annotated CSV folders and run.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

from swc_processing import read_swc, save_swc, rebuild_swc_ids
import os
import re
import pandas as pd


def _safe_name(x):
    s = str(x).strip()
    s = re.sub(r"[^\w\-\.]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s if s else "NA"


def split_swc(input_root, output_root, include_soma=True, split_by_type=True):
    """Split each annotated CSV into per-order (and optional per-type) SWC files."""
    os.makedirs(output_root, exist_ok=True)

    for f in os.listdir(input_root):
        file_path = os.path.join(input_root, f)
        print(f"Processing file: {f}")

        if not f.endswith(".csv"):
            continue

        swc_data = read_swc(file_path)

        if "branch_level" not in swc_data.columns:
            raise ValueError(f"{f} missing column branch_level")
        if "type" not in swc_data.columns:
            raise ValueError(f"{f} missing column type")

        stem = os.path.splitext(f)[0]
        out_base = os.path.join(output_root, stem)
        os.makedirs(out_base, exist_ok=True)

        if split_by_type:
            group_iter = swc_data.groupby(["branch_level", "type"], dropna=False)
        else:
            group_iter = swc_data.groupby("branch_level", dropna=False)


        for key, g in group_iter:
            if g.empty:
                continue

            if split_by_type:
                branch_level, type_val = key
                type_val = int(type_val)

                if type_val == 0:
                    type_name = "spine"
                elif type_val == 1:
                    type_name = "soma"
                elif type_val == 2:
                    type_name = "axon"
                elif type_val in [3, 4]:
                    type_name = "dendrite"
                else:
                    type_name = f"type_{type_val}"

                branch_level_name = _safe_name(branch_level)

                # Optionally attach soma for same branch_level
                if include_soma and type_val != 1:
                    if branch_level == 1:
                        soma = swc_data[(swc_data["type"] == 1)].copy()
                        g = pd.concat([soma, g], ignore_index=True).drop_duplicates(subset=["n"], keep="first")

                out_name = f"{stem}_order_{branch_level_name}_{type_name}.swc"

            else:
                branch_level = key
                branch_level_name = _safe_name(branch_level)

                # Optionally ensure soma is present for this branch_level
                if include_soma:
                    if branch_level == 1:
                        soma = swc_data[(swc_data["type"] == 1)].copy()
                        g = pd.concat([soma, g], ignore_index=True).drop_duplicates(subset=["n"], keep="first")


                out_name = f"{stem}_order_{branch_level_name}.swc"

            out_path = os.path.join(out_base, out_name)

            g = g[["n", "type", "x", "y", "z", "r", "parent"]].copy()
            mask = (g["type"] == 0)
            g.loc[mask, "parent"] = g.loc[mask, "n"]
            g = rebuild_swc_ids(g)
            g["r"] = 1
            save_swc(g, out_path)

    print("Done.")


if __name__ == "__main__":
    input_root = r"D:\DATA\002_Zhaohu\data\250208-4-m2-250328-1\spine_warp_1um_annotated"
    output_root = r"D:\DATA\002_Zhaohu\data\250208-4-m2-250328-1\spine_warp_1um_split_order"

    # split_by_type=True  -> branch_level × type
    # split_by_type=False -> branch_level only
    split_swc(input_root, output_root, include_soma=True, split_by_type=False)
