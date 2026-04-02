"""
Module Name: split_layers
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Split annotated SWC CSVs by brain-region columns (region_LR, region, or LR) and optionally by
    SWC type, with safe filenames and optional scaling.

Functions:
    - _safe_name, _type_to_name: String helpers for output stems.
    - split_swc: Group rows and write one SWC per region (and type).

Usage:
    Configure input_root, output_root, and flags in the main block.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

from swc_processing import read_swc, save_swc, rebuild_swc_ids, scale_swc, scale_swc_r
import os
import re
import pandas as pd


def _safe_name(x):
    s = str(x).strip()
    s = re.sub(r"[^\w\-\.]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s if s else "NA"


def _type_to_name(type_val: int) -> str:
    if type_val == 0:
        return "spine"
    elif type_val == 1:
        return "soma"
    elif type_val == 2:
        return "axon"
    elif type_val in [3, 4]:
        return "dendrite"
    else:
        return f"type_{type_val}"


def split_swc(input_root, output_root, include_soma=True, split_by_type=True, scale=False):
    """Write one SWC per region (and optionally per SWC type)."""
    os.makedirs(output_root, exist_ok=True)

    for f in os.listdir(input_root):
        file_path = os.path.join(input_root, f)
        print(f"Processing file: {f}")

        if not f.endswith(".csv"):
            continue

        swc_data = read_swc(file_path)

        if "region_LR" in swc_data.columns:
            region_col = "region_LR"
        elif "region" in swc_data.columns:
            region_col = "region"
        elif "LR" in swc_data.columns:
            region_col = "LR"
        else:
            raise ValueError(f"{f} needs one of columns: region_LR, region, LR")

        stem = os.path.splitext(f)[0]
        out_base = os.path.join(output_root, stem)
        os.makedirs(out_base, exist_ok=True)

        if split_by_type:
            group_iter = swc_data.groupby([region_col, "type"], dropna=False)
        else:
            group_iter = swc_data.groupby(region_col, dropna=False)


        for key, g in group_iter:
            if g.empty:
                continue

            if split_by_type:
                region_val, type_val = key
                region_name = _safe_name(region_val)
                type_val = int(type_val)
                type_name = _type_to_name(type_val)

                # Optionally attach soma in the same partition
                if include_soma and type_val != 1:
                    soma = swc_data[(swc_data["type"] == 1) & (swc_data[region_col] == region_val)].copy()
                    g = pd.concat([soma, g], ignore_index=True).drop_duplicates(subset=["n"], keep="first")

                out_name = f"{stem}_{region_name}_{type_name}.swc"

            else:
                region_val = key
                region_name = _safe_name(region_val)

                # Region-only split; optionally attach soma for that region
                if include_soma:
                    soma = swc_data[(swc_data["type"] == 1) & (swc_data[region_col] == region_val)].copy()
                    g = pd.concat([soma, g], ignore_index=True).drop_duplicates(subset=["n"], keep="first")

                out_name = f"{stem}_{region_name}.swc"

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
    output_root = r"D:\DATA\002_Zhaohu\data\250208-4-m2-250328-1\spine_warp_1um_split_region"

    # split_by_type=True  -> region × type (stem_region_type)
    # split_by_type=False -> region only (stem_region)
    split_swc(input_root, output_root, include_soma=True, split_by_type=False)
