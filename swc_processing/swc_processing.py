"""
Module Name: swc_processing
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    SWC/CSV I/O, voxel scaling, atlas annotation loading (Nrrd), coordinate transforms (flip, swap,
    rotate, mirror), ID rebuilding, Allen-format helpers, and resolution extraction from LYP sidecars.

Functions:
    - read_swc, save_swc, rebuild_swc_ids: Load and write SWC tables; reindex node IDs.
    - scale_swc, scale_swc_r: Scale coordinates and radii.
    - swc_swap, rotate_xy_plane_90_degrees, flipX/Y/Z, rotate_swc_xy: Geometry transforms.
    - translate_swc, mirror_swc, correct_swc_types, allen_process, extract_resolution: Pipeline helpers.

Usage:
    Import helpers from other lab scripts; module-level paths and atlas env vars are edited per dataset.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

import os
import pandas as pd
import SimpleITK as sitk
import numpy as np
import re
import json
from glob import glob

lyp_root = None

input_root =  r"D:\DATA\002_Zhaohu\data\250208-4-m2-250328-1\swc_1um"
output_root = r"D:\DATA\002_Zhaohu\data\250208-4-m2-250328-1\swc_25um"

# lyp_root = r"D:\DATA\002_Zhaohu\data\20240222-2-241210-2\20240222-2-241210-2\LYP"
scale_factor = [0.713, 0.713, 1.5]
# ymax = 620

# mode = "initial"
# mode = "spine_initial"
mode = None


# Atlas label volume (NRRD) — not included. Use ATLAS_ANNOTATION_NRRD or legacy CCF_ANNOTATION_NRRD.
_atlas_anno_path = os.environ.get(
    "ATLAS_ANNOTATION_NRRD",
    os.environ.get("CCF_ANNOTATION_NRRD", "path/to/atlas_annotation_10um.nrrd"),
)
anno = sitk.ReadImage(_atlas_anno_path)
anno_array = sitk.GetArrayViewFromImage(anno)
anno_array = np.swapaxes(anno_array, 0, 2)  # Swap XZ axis to meet the convention of V3D
anno_axes = ["x", "y", "z"]
anno_size = dict(zip(anno_axes, anno.GetSize()))
anno_space = dict(zip(anno_axes, anno.GetSpacing()))

def read_swc(file_path, ori_swc=True):
    """Load SWC (space- or comma-separated) into a DataFrame."""
    if str(file_path).endswith(".csv"):
        ori_swc = False
        
    if ori_swc:
        columns = ['n', 'type', 'x', 'y', 'z', 'r', 'parent']
        swc_data = pd.read_csv(file_path, sep=r'\s+', comment='#', names=columns)
        return swc_data
    swc_data = pd.read_csv(file_path,sep=',')
    return swc_data

def scale_swc(swc_data, scale_factor):
    """Scale x, y, z columns by a scalar or per-axis factors."""
    if isinstance(scale_factor, int) or isinstance(scale_factor, float):
        swc_data[['x', 'y', 'z']] *= scale_factor
    
    else:
        swc_data['x'] *= scale_factor[0]
        swc_data['y'] *= scale_factor[1]
        swc_data['z'] *= scale_factor[2]
        
    return swc_data

def swc_swap(swc_data):
    swc_data[['x', 'z']] = swc_data[['z', 'x']]
    return swc_data

def rotate_xy_plane_90_degrees(swc_data):
    x_new = swc_data['y'].copy()
    y_new = swc_data['x'].copy()
    swc_data['x'] = x_new
    swc_data['y'] = y_new
    
    return swc_data

def flipY(swc_data, y_max=382):

    swc_data['y'] = y_max - swc_data['y']
    
    return swc_data

def flipZ(swc_data, z_max=455):

    swc_data['z'] = z_max - swc_data['z']
    
    return swc_data
def flipX(swc_data, x_max=935):

    swc_data['x'] = x_max - swc_data['x']
    
    return swc_data

def scale_swc_r(swc_data, scale_factor=None):
    if scale_factor is None:
        swc_data[['r']] = 1
    else:
        swc_data[['r']] *= scale_factor
    return swc_data

def save_swc(swc_data, output_path, ori_swc=True):
    """Write SWC DataFrame to disk (classic SWC or CSV)."""
    if output_path.endswith(".csv"):
        ori_swc = False
    with open(output_path, 'w', encoding='utf-8', newline='') as file:
        if ori_swc:
            new_header = '# ' + ','.join(swc_data.columns) + '\n'
            file.write(new_header)  # comment line before body
            swc_data.to_csv(file, sep=' ', index=False, header=False, float_format='%.4f')
            return
            
        swc_data.to_csv(file, sep=',', index=False, header=True, float_format='%.4f')

def rebuild_swc_ids(swc_data: pd.DataFrame) -> pd.DataFrame:
    """Renumber node ids to 1..N; force soma (type==1) parent to -1; remap parent column."""
    df = swc_data.copy()

    df.loc[df["type"] == 1, "parent"] = -1

    ori_n = df["n"].astype(int)
    ori_parent = df["parent"].astype(int)

    old_ids = ori_n.tolist()
    id_mapping = {old_id: new_id for new_id, old_id in enumerate(old_ids, start=1)}

    df["n"] = ori_n.map(id_mapping)
    df["parent"] = ori_parent.apply(lambda x: -1 if x == -1 else id_mapping.get(int(x), -1))

    return df

def allen_process(swc_file, output_file):
    """Normalize soma parent, round-trip through Allen SDK SWC IO, reindex ids starting at 1."""
    import allensdk.core.swc as swc
    swc_data = read_swc(swc_file)
    swc_data.loc[swc_data["type"] == 1, "parent"] = -1
    save_swc(swc_data, output_file)

    # load swc file
    morphology = swc.read_swc(output_file)
    morphology.save(output_file)
    
    
    swc_data = read_swc(output_file)
    swc_data['n'] += 1  # Add 1 to 'n'
    swc_data['parent'] = swc_data['parent'].apply(lambda p: p + 1 if p != -1 else -1)
    save_swc(swc_data, output_file)

def correct_swc_types(swc_data):
    """Set each node's type to its parent's type when parent is not root (except root nodes)."""
    root_id = swc_data[swc_data['parent'] == -1]['n'].values

    for index, row in swc_data.iterrows():
        parent_id = row['parent']
        if parent_id != -1 and parent_id not in root_id:
            parent_type = swc_data.loc[swc_data['n'] == parent_id, 'type'].values[0]
            if row['type'] != parent_type:
                print(row["n"])
                swc_data.at[index, 'type'] = parent_type
    
    return swc_data

def rotate_swc_xy(swc_data, angle=30, center_x=534//2, center_y=426//2):
    """Rotate x,y around (center_x, center_y) in the XY plane (degrees, CCW as negative theta)."""
    df = swc_data.copy()

    theta = np.radians(-angle)

    rotation_matrix = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)]
    ])

    xy = df[['x', 'y']].values - [center_x, center_y]

    rotated_xy = xy @ rotation_matrix.T

    df[['x', 'y']] = rotated_xy + [center_x, center_y]

    return df

def extract_number_suffix(filename):
    name, ext = os.path.splitext(filename)
    match = re.search(r'(\d+)$', name)
    if match:
        return f"{match.group(1)}{ext}"
    else:
        return filename  # no trailing digits: return as-is


def translate_swc(swc_data, soma_ref):
    """
    Translate the SWC data by a given vector.
    
    Parameters:
    swc_data : pd.DataFrame
        The SWC data to be translated.
    translation_vector : list or np.array
        The translation vector [tx, ty, tz].
        
    Returns:
    pd.DataFrame
        The translated SWC data.
    """
    # Extract the reference soma position
    soma_swc = swc_data[swc_data['type'] == 1].iloc[0]
    translation_vector = np.array([soma_ref['x'] - soma_swc['x'], 
                                   soma_ref['y'] - soma_swc['y'], 
                                   soma_ref['z'] - soma_swc['z']])
    # Apply the translation to the coordinates
    swc_data[['x', 'y', 'z']] += translation_vector
    return swc_data

def mirror_swc(swc_data, reference_swc):
    soma_ref = reference_swc[reference_swc['type'] == 1].iloc[0][['x', 'y', 'z']].values

    swc_data['x'] = 2 * soma_ref[0] - swc_data['x']
    swc_data['y'] = 2 * soma_ref[1] - swc_data['y']
    return swc_data

def extract_resolution(path: str):
    """Parse voxel_size_3d from a JSON sidecar (.lyp style) to a float list."""
    with open(path, "r", encoding="utf-8") as f:
        lyp_data = json.load(f)
    resolution = lyp_data.get("voxel_size_3d", None)
    resolution = [float(x) for x in resolution.split()] if resolution else None
    return resolution


if __name__ == "__main__":
    os.makedirs(output_root, exist_ok=True)
    for f in os.listdir(input_root):
        file_path = os.path.join(input_root, f)
        # output_path = os.path.join(output_root, f.replace("neuron#", ""))
        if mode == "initial" or mode == "spine_initial":
            output_path = os.path.join(output_root, extract_number_suffix(f))
        else:
            output_path = os.path.join(output_root, f)
        # print(f)
        # if not f.startswith("neuron#8.swc"):
        #     continue
        # print(f)
        
        if not f.endswith(".swc"):
            continue
        
        
        
        swc_data = read_swc(file_path)

        if mode == "initial":
            if lyp_root:
                scale_factor = extract_resolution(glob(f"{lyp_root}/*{extract_number_suffix(f).split('.')[0]}.lyp")[0])
            print(scale_factor)
            swc_data = scale_swc(swc_data, scale_factor = scale_factor)
            swc_data = scale_swc(swc_data, scale_factor = 1/25)
            swc_data = scale_swc_r(swc_data, scale_factor = 1/5)
            swc_data = rebuild_swc_ids(swc_data)
            swc_data = correct_swc_types(swc_data)
        elif mode == "spine_initial":
            if lyp_root:
                scale_factor = extract_resolution(glob(f"{lyp_root}/*{extract_number_suffix(f).split('.')[0]}.lyp")[0])
            print(scale_factor)
            swc_data = scale_swc(swc_data, scale_factor = scale_factor)
            # swc_data = scale_swc(swc_data, scale_factor = 1/25)
            # swc_data = scale_swc_r(swc_data, scale_factor = 1/25)
            swc_data = rebuild_swc_ids(swc_data)
            swc_data = correct_swc_types(swc_data)

        else:            
            swc_data = scale_swc(swc_data, scale_factor = 1/25)
            swc_data = scale_swc_r(swc_data, scale_factor = 1/5)
            
            
            # swc_data [["z"]] -= 47.06
            # swc_data = scale_swc_r(swc_data)
            # swc_data.loc[swc_data['parent'] == -1, "r"] = 208
            
            # swc_data["type"] = 3
            
            # swc_data.loc[swc_data['type'] == 0, "type"] = 4
            # swc_data.loc[swc_data['type'] == 1, "parent"] = -1
            
            # swc_data = scale_swc_r(swc_data, scale_factor = 25)
            
            # swc_data = rotate_xy_plane_90_degrees(swc_data)
            # swc_data = check_and_transform_hemisphere(swc_data)
            # swc_data = swc_data.loc[:, ["n","type","x","y","z","r","parent","region"]]
            

            # axon_swc = read_swc(os.path.join(axon_root, f.replace('_local_registered_data', '')))
            # swc_data["type"] = axon_swc["type"]
            
            
            # swc_data = flipY(swc_data, y_max=ymax)
            # swc_data = flipZ(swc_data)
            # swc_data = flipX(swc_data)
            
            # swc_data = rotate_swc_xy(swc_data)
            # swc_data = rebuild_swc_ids(swc_data)
            # swc_data = correct_swc_types(swc_data)
            
            # ref_swc = read_swc(os.path.join(ref_root, os.path.basename(output_path)))
            # soma_ref = ref_swc[ref_swc['type'] == 1].iloc[0]
            # swc_data = translate_swc(swc_data, soma_ref)
            # swc_data = rotate_swc_xy(swc_data, angle=180, center_x=soma_ref['x'], center_y=soma_ref['y'])
            # swc_data = mirror_swc(swc_data, ref_swc)
            
            
        swc_data [["y"]] -= 90
        save_swc(swc_data, output_path)
        # save_swc(swc_data, output_path, ori_swc=False)
        
        # break