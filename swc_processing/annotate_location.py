"""
Module Name: annotate_location
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Map SWC node coordinates to Allen/CCF-style region IDs, acronyms, hierarchy paths, and left/right
    labels using a voxel-count reference table and atlas annotation volume; batch-process folders to CSV.

Functions:
    - id2abbr, abbr2id, id2path, region2path: Region lookup helpers.
    - coord2abbr, annotate_swc, annotate_path, annotate_splited_path, annotate_LR, annotate: Full annotation pipeline.
    - save_swc: Write annotated tables.

Usage:
    Typically invoked as ``python annotate_location.py <input_dir> <output_dir>`` with env paths for atlas assets.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

from typing import Sequence
import numpy as np
import pandas as pd
import os
from swc_processing import read_swc, anno_array, anno_size, anno_space
import sys

_atlas_voxel_csv = os.environ.get(
    "ATLAS_VOXEL_COUNT_CSV",
    os.environ.get("CCF_VOXEL_COUNT_CSV", "path/to/voxel_count_and_differences.csv"),
)
bs_level = pd.read_csv(_atlas_voxel_csv, sep=',', index_col=0)

def id2abbr(region_id: int) -> str:
    """Convert an atlas region ID to its corresponding region abbreviation.

    Parameters:
    ----------
    region_id : int
        The unique ID of a brain region in the reference atlas.

    Returns:
    -------
    str
        The abbreviation (acronym) of the brain region.
    """
    return bs_level.at[region_id, 'acronym']

def abbr2id(abbr: str) -> int:
    """Convert a brain region abbreviation to its corresponding ID.

    Parameters:
    ----------
    abbr : str
        The abbreviation of a brain region.

    Returns:
    -------
    int
        The unique ID of the brain region in the reference atlas.
    """
    return bs_level[bs_level['acronym'] == abbr[0]].index[0]

def id2path(region_id: int) -> str:
    """Get the structural hierarchy path for a given region ID.

    Parameters:
    ----------
    region_id : int
        The unique ID of a brain region.

    Returns:
    -------
    list of int
        A list of region IDs representing the hierarchy path from the root to the specified region.
    """
    path = bs_level.at[region_id, 'structure_id_path']
    return [int(num) for num in path.strip("/").split("/")]

def coord2abbr(point: Sequence[float]) -> str:
    """Retrieve the region abbreviation for a 3D coordinate in the brain.

    Parameters:
    ----------
    point : Sequence[float]
        A 3D coordinate [x, y, z].

    Returns:
    -------
    str
        The abbreviation of the region containing the specified coordinate, or 'unknown' if outside region bounds.
    """
    p = np.array(point, dtype=float)
    assert p.shape == (3,)
    p /= (anno_space['x'], anno_space['y'], anno_space['z'])
    p = p.round().astype(int)
    if 0 <= p[0] < anno_size['x'] and 0 <= p[1] < anno_size['y'] and 0 <= p[2] < anno_size['z']:
        region_id = anno_array[p[0], p[1], p[2]]
        if region_id != 0:
            return id2abbr(region_id)
        
    return 'unknown'

def region2path(ragion_name: str) -> str:
    """Retrieve the structural path for a given region abbreviation.

    Parameters:
    ----------
    ragion_name : str
        The abbreviation of the region.

    Returns:
    -------
    str
        A string representing the hierarchical path of the region, separated by '|', or "null" if unknown.
    """
    if ragion_name == "unknown":
        return "null"
    
    region_id = abbr2id(ragion_name)
    path = [id2abbr(int(i)) for i in id2path(region_id)]
    path = '|'.join(path)
    return path

def LRjudger(point_z: Sequence[float]) -> str:
    """Determine the hemisphere (left or right) based on the z-coordinate.

    Parameters:
    ----------
    point_z : Sequence[float]
        The z-coordinate of a point.

    Returns:
    -------
    str
        'Right' if the point is in the right hemisphere, otherwise 'Left'.
    """
    if point_z[0] > ((anno_size['z'] - 1) / 2 * anno_space['z']):
        return "Right"
    return  "Left"
    
def annotate_swc(swc: pd.DataFrame) -> pd.Series:
    """Annotate SWC nodes with their corresponding brain region abbreviations.

    Parameters:
    ----------
    swc : pd.DataFrame
        SWC data as a DataFrame with 'x', 'y', and 'z' coordinates.

    Returns:
    -------
    pd.Series
        A Series with region abbreviations for each node in the SWC data.
    """
    return swc.apply(lambda r: coord2abbr(r[['x', 'y', 'z']].values), axis=1)

def annotate_path(swc: pd.DataFrame) -> pd.Series:
    """Annotate SWC nodes with their hierarchical paths in the brain.

    Parameters:
    ----------
    swc : pd.DataFrame
        SWC data as a DataFrame with a 'region' column.

    Returns:
    -------
    pd.Series
        A Series with hierarchical paths for each node's region.
    """
    return swc.apply(lambda r: region2path(r[['region']].values), axis=1)

def annotate_splited_path(swc: pd.DataFrame) -> pd.DataFrame:
    """Annotate SWC nodes with their hierarchical paths in the brain.

    Parameters:
    ----------
    swc : pd.DataFrame
        SWC data as a DataFrame with a 'region' column.

    Returns:
    -------
    pd.Series
        A Series with hierarchical paths for each node's region.
    """
    paths = swc.apply(lambda r: region2path(r[['region']].values), axis=1)
    path_split = paths.str.split("|", expand=True)
    path_split.columns = [f'level_{i}' for i in range(path_split.shape[1])]
    swc_with_path = pd.concat([swc.reset_index(drop=True), path_split], axis=1)
    return swc_with_path

def annotate_LR(swc: pd.DataFrame) -> pd.Series:
    """Annotate SWC nodes with left or right hemisphere information.

    Parameters:
    ----------
    swc : pd.DataFrame
        SWC data as a DataFrame with 'z' coordinates.

    Returns:
    -------
    pd.Series
        A Series indicating the hemisphere (left or right) for each node.
    """
    return swc.apply(lambda r: LRjudger(r[['z']].values), axis=1)

def annotate(swc):
    """Annotate SWC data with node types, region abbreviations, hierarchical paths, and hemisphere.

    Parameters:
    ----------
    swc : pd.DataFrame
        SWC data as a DataFrame with 'n', 'type', 'x', 'y', 'z', 'radius', 'parent' columns.

    Returns:
    -------
    pd.DataFrame
        Annotated SWC DataFrame with additional columns:
        - 'node_type': Node classification (root, branch, or terminal).
        - 'region': Region abbreviation.
        - 'path': Region hierarchy path.
        - 'LR': Hemisphere ('Left' or 'Right').
        - 'region_LR': Combined region and hemisphere information.
    """
    # node type, topological annotation
    root = swc.index[swc['parent'] == -1]
    children_counts = swc['parent'].value_counts()
    branch = children_counts.index[children_counts.values > 1]
    terminal = swc["n"][~swc["n"].isin(filter(lambda x: x != -1, swc['parent']))].values
    
    swc['node_type'] = 'G'
    swc.loc[swc["n"].isin(branch), 'node_type'] = 'B'
    swc.loc[swc["n"].isin(terminal), 'node_type'] = 'T'
    swc.loc[root, "node_type"] = 'R'
    # atlas region annotation
    swc['region'] = annotate_swc(swc)
    swc['LR'] = annotate_LR(swc)
    swc['path'] = annotate_path(swc)
    # swc = annotate_splited_path(swc)

    swc['region_LR'] = swc['region'] + "_" + swc["LR"].str[0]
    return swc

def save_swc(swc_data, output_path):
    """Save annotated SWC data to a CSV file with adjusted radius values.

    Parameters:
    ----------
    swc_data : pd.DataFrame
        Annotated SWC data with columns including 'type', 'r', and 'node_type'.

    output_path : str
        File path to save the CSV output.

    Notes:
    -----
    Radius values are adjusted based on node type for better visualization.
    """
    swc_data["type"] = swc_data["type"].astype(int)
    swc_data["r"] = swc_data["r"].astype(int)
    swc_data["parent"] = swc_data["parent"].astype(int)
    
    swc_data.loc[swc_data["type"] == 2, "r"] = 5
    swc_data.loc[swc_data["node_type"] == "R", "r"] = 20
    swc_data.loc[swc_data["node_type"] == "B", "r"] = 5
    swc_data.loc[swc_data["node_type"] == "T", "r"] = 5
    
    with open(output_path, 'w', encoding='utf-8', newline='') as file:
        swc_data.to_csv(file, index=False, header=True, float_format='%.4f')

if __name__ == '__main__':

    input_root  = r"D:\DATA\002_Zhaohu\data\250208-4-m2-250328-1\soma_25um"
    output_root = r"D:\DATA\002_Zhaohu\data\250208-4-m2-250328-1\soma_25um_annotated"
    if sys.argv.__len__() > 1:
        input_root  = sys.argv[1]
        output_root = sys.argv[2]
    
    os.makedirs(output_root, exist_ok=True)
    for f in os.listdir(input_root):
        # if not f.split('_')[1].split('_')[0] in ["c19", "c20", "c21", "c22", "c24", "c29"]:
        #     continue
        print(f)
        output_path = os.path.join(output_root, os.path.basename(f).replace("swc", "csv"))
        
        swc = read_swc(os.path.join(input_root, os.path.basename(f)))        
        swc = annotate(swc)
        save_swc(swc, output_path)