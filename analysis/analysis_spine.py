"""
Module Name: analysis_spine
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Spine analysis on annotated SWC: assign spines to branches, layer/order statistics, Sholl-style
    summaries, atlas-aware region helpers, neurom features, and Excel aggregation.

Functions:
    - Region helpers (id2abbr, coord2abbr, etc.), annotate_spine_branch, result_gather, save_excel.
    - Metrics and plotting utilities for spine distributions along dendrites.

Usage:
    Set data roots and run batch processing blocks, or import specific annotators.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

from typing import Sequence
import numpy as np
from vedo import Plotter, Circle, Points, Text2D, Line, Sphere
import pandas as pd
from pathlib import Path
import os
from swc_processing import read_swc, save_swc, anno_array, anno_size, anno_space
from sklearn.neighbors import NearestNeighbors
import neurom as nm
from neurom import features, iter_sections
import shutil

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
    # swc['path'] = annotate_path(swc)
    swc['LR'] = annotate_LR(swc)
    swc['region_LR'] = swc['region'] + "_" + swc["LR"].str[0]
    return swc

def node_save_swc(swc_data, output_path):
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
    
    swc_data.loc[swc["type"] == 2, "r"] = 5
    swc_data.loc[swc_data["node_type"] == "R", "r"] = 20
    swc_data.loc[swc_data["node_type"] == "B", "r"] = 5
    swc_data.loc[swc_data["node_type"] == "T", "r"] = 5
    
    with open(output_path, 'w', encoding='utf-8', newline='') as file:
        swc_data.to_csv(file, index=False, header=True, float_format='%.4f')

# ================================================================branch level
def annotate_branches(swc_data, neuron, output_path=None):
    """
    Annotate each point in the SWC data with its branch level based on neuron morphology.

    Parameters:
    ----------
    swc_data : pd.DataFrame
        The SWC data with columns ['n', 'type', 'x', 'y', 'z', 'radius', 'parent'].
        
    neuron : neurom.core.Neuron
        A loaded neuron object representing the morphology of the SWC data.
        
    output_path : str, optional
        If provided, the annotated SWC data will be saved to this path. Default is None.

    Returns:
    -------
    pd.DataFrame
        Annotated SWC data with a new column 'branch_level' indicating the branch level 
        for each point (-1 if not matched).

    Notes:
    -----
    The function iterates through each section of the neuron's morphology, 
    calculates the branch level for each point, and matches the coordinates in swc_data to annotate.
    """
    swc_data['branch_level'] = -1
    swc_data[['x', 'y', 'z']] = swc_data[['x', 'y', 'z']].round(4).astype('float32')
    for s in iter_sections(neuron.neurites):    
        level = features.section.branch_order(s)
        points = s.points
        for p in points:
            match_idx = swc_data[(swc_data["x"] == p[0]) & 
                                 (swc_data["y"] == p[1]) & 
                                 (swc_data["z"] == p[2])].index
            
            swc_data.loc[match_idx, "branch_level"] = level
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        save_swc(swc_data, output_path, ori_swc=False)
    return swc_data

def annotate_spine_branch(spine_data, dendrite_data):
    """
    Assign each spine point to nearest dendrite node: copy branch_level and parent id from dendrite_data.
    """
    # spine_points = np.array([[row['x'], row['y'], row['z']]  for _, row in spine_data.iterrows()])
    # dendrite_points = np.array([[row['x'], row['y'], row['z']]  for _, row in dendrite_data.iterrows()])
    # nbrs = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(dendrite_points)
    # nearest-neighbor (legacy loop)
    # distances, indices = nbrs.kneighbors(spine_points)
    # level_list = []
    # nearest_n_list = []
    # for i in range(spine_points.shape[0]):
    #     dendrit_match_idx = dendrite_data[dendrite_data.apply(
    #         lambda row: np.all(row[['x', 'y', 'z']].values == dendrite_points[indices[i][0]]), axis=1
    #         )].index
    #     level = dendrite_data.loc[dendrit_match_idx, "branch_level"].values[0]
    #     level_list.append(level)
    #     nearest_n = dendrite_data.loc[dendrit_match_idx, "n"].values[0]
    #     nearest_n_list.append(nearest_n)
    # spine_data['parent'] = nearest_n_list
    # spine_data['branch_level'] = level_list

    nbrs = NearestNeighbors(n_neighbors=1).fit(dendrite_data[['x','y','z']].values)

    idx = nbrs.kneighbors(spine_data[['x','y','z']].values,
                          return_distance=False).ravel()

    spine_data = spine_data.copy()
    spine_data['parent'] = dendrite_data['n'].values[idx]
    spine_data['branch_level'] = dendrite_data['branch_level'].values[idx]
    return spine_data

def branch_level_wo_spine(swc_data, output_path):
    """
    Annotate branch levels on non-spine nodes, save temp SWC for neurom, then reload with annotations.
    """
    branch_data = swc_data[swc_data["type"] != 0].copy()
    save_swc(branch_data, output_path, ori_swc=True)
    
    neuron = nm.load_morphology(output_path)
    swc_data = read_swc(output_path)
    swc_data = annotate_branches(swc_data, neuron)
    
    return swc_data

def add_branch_level(swc_data, neuron_path):
    """
    Merge branch-annotated dendrite + soma with spine rows assigned via nearest dendrite.
    """
    branch_data = branch_level_wo_spine(swc_data, neuron_path)
    spine_data = swc_data[swc_data['type'] == 0].copy()
    dendrite_data = branch_data[(branch_data['type'] == 1) | (branch_data["type"] == 3)]
    spine_branch_data = annotate_spine_branch(spine_data, dendrite_data)

    df_combined = pd.concat([branch_data, spine_branch_data], axis=0, ignore_index=True)

    return df_combined



def calculate_region_lengths(swc_df, region_column='region', order_column='branch_level'):
    """
    Calculate the total length of dendrite distance within each brain region.

    Parameters:
    ----------
    swc_df : pd.DataFrame
        DataFrame containing SWC structure information with 'n', 'x', 'y', 'z', 'parent', and 'region' columns.
        
    region_column : str
        Column name for the brain region, default is 'region'.

    Returns:
    -------
    dict 
        region_lengths: {region: {order: distance}}
    """
    region_type = swc_df[region_column].unique()
    region_lengths = { region:{} for region in region_type }

    node_dict = swc_df.set_index('n').to_dict(orient='index')
    for _, row in swc_df.iterrows():
        parent_id = row['parent']
        if parent_id == -1:
            continue
        current_coords = np.array([row['x'], row['y'], row['z']])
        parent_coords = np.array([node_dict[parent_id]['x'], node_dict[parent_id]['y'], node_dict[parent_id]['z']])
        distance = np.linalg.norm(current_coords - parent_coords)

        current_region = row[region_column]
        parent_region = node_dict[parent_id][region_column]
        current_order =  int(row[order_column])
        parent_order = int(node_dict[parent_id][order_column])
        order = min(current_order, parent_order)
        if order == 0:
            order = 1

        if current_region == parent_region:
            region_lengths[current_region][order] = region_lengths[current_region].get(order, 0) + distance
        else:
            half_distance = distance / 2
            region_lengths[current_region][order] = region_lengths[current_region].get(order, 0) + half_distance
            region_lengths[parent_region][order] = region_lengths[parent_region].get(order, 0) + half_distance
    # Cast to native Python float for JSON/Excel
    region_lengths = {
        region: {order: float(length) for order, length in order_dict.items()}
        for region, order_dict in region_lengths.items()
    }
    # print(region_lengths)
    return region_lengths


def cal_spine_num(swc_df, region_column='region', order_column='branch_level'):
    '''
    Spine counts per region and branch order.
    inputs:
        - swc_df
        - region_column
            str: The name of region column
        - order_column
            str: The name of order column
    outputs:
        dict{dict}
            - spine_num: {layer: {order: num}}
    '''
    region_type = swc_df[region_column].unique()
    spine_num = { region:{} for region in region_type }

    for _, row in swc_df.iterrows():
        region = row[region_column]
        order = row[order_column]
        spine_num[region][order] = spine_num[region].get(order, 0) + 1
    
    return spine_num

def dendrite_length_layer(dendrite_path_layer_order):
    '''
    Sum dendrite path length per region (layer).
    inputs:
        - dendrite_path_layer_order
            dict{layer: {order: length}}
    outputs:
        - length_layer
            dict{layer: length}
    '''
    length_layer = {}
    for layer, layer_dict in dendrite_path_layer_order.items():
        for order, length in layer_dict.items():
            length_layer[layer] = length_layer.get(layer, 0) + length
    length_layer = dict(sorted(length_layer.items(), key=lambda item: item[1], reverse=True))
    return length_layer

def spine_num_layer(spine_num_layer_order):
    '''
    Sum spine counts per region (layer).
    inputs:
        - spine_num_layer_order
            dict{layer: {order: num}}
    outputs:
        - num_layer
            dict{layer: num}
    '''
    num_layer = {}
    for layer, layer_dict in spine_num_layer_order.items():
        for order, num in layer_dict.items():
            num_layer[layer] = num_layer.get(layer, 0) + num
    num_layer = dict(sorted(num_layer.items(), key=lambda item: item[1], reverse=True))
    return num_layer

def spine_density_neuron_dendrite(length_layer, num_layer):
    '''
    Global spine density: total spines / total dendrite length across layers.
    inputs:
        - length_layer: dendrite length of different layers
            dict {layer: length}
        - num_layer: spine nums of different layers
            dict {layer: num}
    outputs: 
        - total_num/ total_length
    '''
    total_length = 0
    for layer, length in length_layer.items():
        total_length += length
    
    total_num = 0
    for layer, num in num_layer.items():
        total_num += num

    return total_num/ total_length

def spine_density_neuron_segment(num_layer, neuron):
    '''
    Spine density vs number of basal dendrite sections (neurom).
    inputs:
        - num_layer: spine nums of different layers
            dict {layer: num}
        - neuron: neurom morphology (no spines)
    outputs: 
        - total_num/ n_segments
    '''
    total_num = 0
    for layer, num in num_layer.items():
        total_num += num
    # total_sections = sum(features.neurite.number_of_sections(n) for n in neuron.neurites)
    n_segments = features.get('number_of_sections', neuron, neurite_type=nm.BASAL_DENDRITE)
    
    return total_num/ n_segments

def order_contain_layers(swc_df, order_column='branch_level', layer_column='region'):
    '''
    Map each branch order to the set of regions (layers) it touches.
    inputs:
        - swc_df
        - order_column
        - layer_column
    outputs:
        - order_layers:
            dict {order: [layers]}
    '''
    order_layers = {}
    order_type = swc_df[order_column].unique()
    for order in order_type:
        swc = swc_df[swc_df[order_column] == order]
        layer = swc[layer_column].unique()
        # native Python types for JSON
        order_layers[int(order)] = list(layer)
    order_layers = dict(sorted(order_layers.items()))
    return order_layers

def dendrite_length_order(dendrite_path_layer_order):
    '''
    Sum dendrite length per branch order.
    inputs:
        - dendrite_path_layer_order
            dict{layer: {order: length}}
    outputs:
        - length_order
            dict{order: length}
    '''
    length_order = {}
    for layer, layer_dict in dendrite_path_layer_order.items():
        for order, length in layer_dict.items():
            length_order[order] = length_order.get(order, 0) + length

    length_order = dict(sorted(length_order.items()))
    return length_order

def spine_num_order(spine_num_layer_order):
    '''
    Sum spine counts per branch order.
    inputs:
        - spine_num_layer_order
            dict{layer: {order: num}}
    outputs:
        - num_order
            dict{order: num}
    '''
    num_order = {}
    for layer, layer_dict in spine_num_layer_order.items():
        for order, num in layer_dict.items():
            num_order[order] = num_order.get(order, 0) + num
    num_order = dict(sorted(num_order.items()))
    return num_order

def spine_density_order_dendrite(length_order, num_order):
    '''
    Spine density per branch order (spines / dendrite length).
    inputs:
        - length_order:
            dict {order: length}
        - num_order:
            dict {order: num}
    outputs:
        - spine_dendrite_order 
            dict {order: density}
    '''
    spine_dendrite_order = {}
    for order, length in length_order.items():
        if order not in num_order.keys():
            spine_dendrite_order[order] = 0
            continue
        
        spine_dendrite_order[order] = num_order[order] / length
    spine_dendrite_order = dict(sorted(spine_dendrite_order.items()))
    return spine_dendrite_order

def order_and_behind_contain_layers(order_layers, order_number):
    '''
    Union of regions for branch orders >= order_number.
    inputs:
        - order_layers
            dict {order: [layers]}
        - order_number
            int: Only calculate order & behind 
    outputs:
        - order_and_behind
    '''
    order_and_behind = np.array([])
    for order, layers_list in order_layers.items():
        if int(order) >= int(order_number):
            order_and_behind = np.concatenate((order_and_behind, layers_list))
    
    return np.sort(np.unique(order_and_behind))

def order_and_behind_dendrite_length(length_order, order_number):
    '''
    Sum dendrite length for orders >= order_number.
    inputs:
        - length_order
            dict{order: length}
        - order_number
            int: Only calculate order & behind 
    outputs:
        - order_and_behind
            int 
    '''
    order_and_behind = 0
    for order, length in length_order.items():
        if int(order) >= int(order_number):
            order_and_behind = order_and_behind + length
    
    return order_and_behind

def order_and_behind_spine_num(num_order, order_number):
    '''
    Sum spine counts for orders >= order_number.
    inputs:
        - num_order
            dict{order: num}
        - order_number
            int: Only calculate order & behind 
    outputs:
        - order_and_behind
            int 
    '''
    order_and_behind = 0
    for order, num in num_order.items():
        if int(order) >= int(order_number):
            order_and_behind = order_and_behind + num
    
    return order_and_behind

def order_and_behind_spine_density_order_dendrite(order_and_behind_dendrite_length, order_and_behind_spine_num):
    '''
    Density for pooled orders >= cutoff: spines / dendrite length.
    inputs:
        - order_and_behind_dendrite_length:
            int
        - order_and_behind_spine_num:
            int
    outputs:
        - order_and_behind_spine_dendrite_density
            int
    '''
    return order_and_behind_spine_num / order_and_behind_dendrite_length

def result_gather(neuron, swc, dendrite, spine, file_name):
    """
    Aggregate per-neuron spine/dendrite metrics into one dict for Excel export.
    """
    result_dict = {'neuron_name': file_name.split(".")[0]}
    dendrite_path_layer_order = calculate_region_lengths(dendrite, region_column='region', order_column='branch_level')
    spine_num_layer_order = cal_spine_num(spine, region_column='region', order_column='branch_level')

    # Total
    length_layer = dendrite_length_layer(dendrite_path_layer_order)
    num_layer = spine_num_layer(spine_num_layer_order)
    spine_dendrite_density = spine_density_neuron_dendrite(length_layer, num_layer)
    spine_segment_density = spine_density_neuron_segment(num_layer, neuron)

    # details
    order_layers = order_contain_layers(swc, order_column='branch_level', layer_column='region')
    length_order = dendrite_length_order(dendrite_path_layer_order)
    num_order = spine_num_order(spine_num_layer_order)
    spine_dendrite_order = spine_density_order_dendrite(length_order, num_order)

    # branch_level 1 2 3 4 5
    order_1_and_behind_layers = order_and_behind_contain_layers(order_layers, 1)
    order_1_and_behind_dendrite_length = order_and_behind_dendrite_length(length_order, 1)
    order_1_and_behind_spine_num = order_and_behind_spine_num(num_order, 1)
    order_1_and_behind_spine_density_order_dendrite =  order_and_behind_spine_density_order_dendrite(order_1_and_behind_dendrite_length, order_1_and_behind_spine_num)

    order_2_and_behind_layers = order_and_behind_contain_layers(order_layers, 2)
    order_2_and_behind_dendrite_length = order_and_behind_dendrite_length(length_order, 2)
    order_2_and_behind_spine_num = order_and_behind_spine_num(num_order, 2)
    order_2_and_behind_spine_density_order_dendrite =  order_and_behind_spine_density_order_dendrite(order_2_and_behind_dendrite_length, order_2_and_behind_spine_num)

    order_3_and_behind_layers = order_and_behind_contain_layers(order_layers, 3)
    order_3_and_behind_dendrite_length = order_and_behind_dendrite_length(length_order, 3)
    order_3_and_behind_spine_num = order_and_behind_spine_num(num_order, 3)
    order_3_and_behind_spine_density_order_dendrite =  order_and_behind_spine_density_order_dendrite(order_3_and_behind_dendrite_length, order_3_and_behind_spine_num)

    order_4_and_behind_layers = order_and_behind_contain_layers(order_layers, 4)
    order_4_and_behind_dendrite_length = order_and_behind_dendrite_length(length_order, 4)
    order_4_and_behind_spine_num = order_and_behind_spine_num(num_order, 4)
    order_4_and_behind_spine_density_order_dendrite =  order_and_behind_spine_density_order_dendrite(order_4_and_behind_dendrite_length, order_4_and_behind_spine_num)

    order_5_and_behind_layers = order_and_behind_contain_layers(order_layers, 5)
    order_5_and_behind_dendrite_length = order_and_behind_dendrite_length(length_order, 5)
    order_5_and_behind_spine_num = order_and_behind_spine_num(num_order, 5)
    order_5_and_behind_spine_density_order_dendrite =  order_and_behind_spine_density_order_dendrite(order_5_and_behind_dendrite_length, order_5_and_behind_spine_num)

    result_dict['dendrite path distance of each layer'] = length_layer
    result_dict['spine number of each layer'] = num_layer
    result_dict['spine density of each neuron'] = spine_dendrite_density
    result_dict['spine density of each segment of neuron'] = spine_segment_density

    result_dict['each order contains which brain regions and which layers'] = order_layers
    result_dict['dendrite path distance in each order'] = length_order
    result_dict['spine number in each order'] = num_order
    result_dict['spine density of each order'] = spine_dendrite_order

    result_dict['order 1 and behind orders contains which brain regions and which layers'] = order_1_and_behind_layers
    result_dict['dendrite path distance in order 1 and behind orders'] = order_1_and_behind_dendrite_length
    result_dict['spine number in order 1 and behind orders'] = order_1_and_behind_spine_num
    result_dict['spine density of order 1 and behind orders'] = order_1_and_behind_spine_density_order_dendrite

    result_dict['order 2 and behind orders contains which brain regions and which layers'] = order_2_and_behind_layers
    result_dict['dendrite path distance in order 2 and behind orders'] = order_2_and_behind_dendrite_length
    result_dict['spine number in order 2 and behind orders'] = order_2_and_behind_spine_num
    result_dict['spine density of order 2 and behind orders'] = order_2_and_behind_spine_density_order_dendrite

    result_dict['order 3 and behind orders contains which brain regions and which layers'] = order_3_and_behind_layers
    result_dict['dendrite path distance in order 3 and behind orders'] = order_3_and_behind_dendrite_length
    result_dict['spine number in order 3 and behind orders'] = order_3_and_behind_spine_num
    result_dict['spine density of order 3 and behind orders'] = order_3_and_behind_spine_density_order_dendrite

    result_dict['order 4 and behind orders contains which brain regions and which layers'] = order_4_and_behind_layers
    result_dict['dendrite path distance in order 4 and behind orders'] = order_4_and_behind_dendrite_length
    result_dict['spine number in order 4 and behind orders'] = order_4_and_behind_spine_num
    result_dict['spine density of order 4 and behind orders'] = order_4_and_behind_spine_density_order_dendrite

    result_dict['order 5 and behind orders contains which brain regions and which layers'] = order_5_and_behind_layers
    result_dict['dendrite path distance in order 5 and behind orders'] = order_5_and_behind_dendrite_length
    result_dict['spine number in order 5 and behind orders'] = order_5_and_behind_spine_num
    result_dict['spine density of order 5 and behind orders'] = order_5_and_behind_spine_density_order_dendrite

    return result_dict

def save_excel(res_dict, output_path):
    """Write a single-row DataFrame to one .xlsx file."""
    feature_df= pd.DataFrame(res_dict)
    with pd.ExcelWriter(output_path) as writer:
        feature_df.to_excel(writer, index=False)


# ========================= Geometry utils =======================
def swc_to_projected_area_on_plane(points_xyz: np.ndarray, normal_plane):
    """Project 3D points onto a plane; also return 2D coords in that plane.
    normal_plane = (a,b,c,d) for ax+by+cz+d=0.
    Returns: projected_points(3D Nx3), projected_2d_points( Nx2 )
    """
    a, b, c, d = normal_plane
    normal = np.array([a, b, c], dtype=float)
    pts = np.asarray(points_xyz, dtype=float)
    # 3D projection
    denom = float(np.dot(normal, normal))
    proj = pts - np.outer(np.dot(pts, normal) + d, normal) / denom
    # 2D basis on plane
    arbitrary = np.array([1.0, 0.0, 0.0]) if normal[0] == 0 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(normal, arbitrary)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    proj2d = np.dot(proj, np.vstack([x_axis, y_axis]).T)
    return proj, proj2d

# ========================= Core helpers =========================
def load_branches(swc_df, cols=("x","y","z")):
    """Return list of segments as ((x1,y1[,(z1)]),(x2,y2[,(z2)]))."""
    # points dict by node id
    if len(cols) == 3:
        pts = {int(r['n']): (float(r[cols[0]]), float(r[cols[1]]), float(r[cols[2]])) for _, r in swc_df.iterrows()}
    else:
        pts = {int(r['n']): (float(r[cols[0]]), float(r[cols[1]])) for _, r in swc_df.iterrows()}
    segs = []
    for _, r in swc_df.iterrows():
        nid = int(r['n']); pid = int(r['parent'])
        if pid != -1 and pid in pts:
            segs.append((pts[pid], pts[nid]))
    return segs

def max_radius_by_points(swc_df, center, radius_step, cols):
    pts = [tuple(float(x) for x in (row[cols[0]], row[cols[1]]) + ((row[cols[2]],) if len(cols)==3 else ())) for _, row in swc_df.iterrows()]
    c = np.array(center, dtype=float)
    mr = 0.0
    for p in pts:
        d = np.linalg.norm(np.array(p) - c)
        if d > mr:
            mr = d
    mr = (mr // radius_step + 1) * radius_step
    return float(mr)

def dendrite_path_distance_spheroid(dendrite_df, center, max_radius, radius_step, cols):
    segs = load_branches(dendrite_df, cols)
    radii = np.arange(radius_step, max_radius + radius_step, radius_step)
    res = {}
    c = np.array(center, dtype=float)
    for r in radii:
        total = 0.0
        for p1, p2 in segs:
            d1 = np.linalg.norm(np.array(p1) - c)
            d2 = np.linalg.norm(np.array(p2) - c)
            if (d1 - r) * (d2 - r) < 0:  # crosses boundary
                t = (r - d1) / (d2 - d1)
                crossing = (1 - t) * np.array(p1) + t * np.array(p2)
                path = np.linalg.norm(crossing - (np.array(p1) if d1 < r else np.array(p2)))
            elif (d1 < r) and (d2 < r):
                path = np.linalg.norm(np.array(p1) - np.array(p2))
            else:
                path = 0.0
            total += path
        res[r] = total
    return res

def spine_number_in_spheroid(spine_df, center, max_radius, radius_step, cols):
    radii = np.arange(radius_step, max_radius + radius_step, radius_step)
    c = np.array(center, dtype=float)
    pts = [tuple(float(x) for x in (row[cols[0]], row[cols[1]]) + ((row[cols[2]],) if len(cols)==3 else ())) for _, row in spine_df.iterrows()]
    out = {}
    for r in radii:
        out[r] = sum(1 for p in pts if np.linalg.norm(np.array(p) - c) < r)
    return out

def spine_density_per_radius(dendrite_df, spine_df, center, max_radius, radius_step, cols):
    path = dendrite_path_distance_spheroid(dendrite_df, center, max_radius, radius_step, cols)
    cnt = spine_number_in_spheroid(spine_df, center, max_radius, radius_step, cols)
    return {r: (cnt[r] / path[r] if path[r] != 0 else 0.0) for r in path}

def spine_density_cnt_over_radius(spine_df, center, max_radius, radius_step, cols):
    cnt = spine_number_in_spheroid(spine_df, center, max_radius, radius_step, cols)
    return {r: (cnt[r] / r if r != 0 else 0.0) for r in cnt}

def to_spheres(delta_by_radius):
    keys = sorted(delta_by_radius.keys())
    out = {}
    for i, r in enumerate(keys[:-1]):
        out[r] = delta_by_radius[keys[i+1]] - delta_by_radius[r]
    return out

# ========================= Visualization ========================
def visualize(dendrite_df, spine_df, center, max_radius, radius_step, mode):
    plotter = Plotter()
    radii = np.arange(radius_step, max_radius + radius_step, radius_step)
    if mode == "3D":
        for r in radii:
            plotter += Sphere(pos=center, r=r).c("gray").alpha(0.03)
        segs = load_branches(dendrite_df, ("x","y","z"))
        for p1, p2 in segs:
            plotter += Line(p1, p2, c="green", lw=5)
        pts = [(row['x'], row['y'], row['z']) for _, row in spine_df.iterrows()]
        if len(pts):
            plotter += Points(pts, r=5, c="red")
        plotter += Text2D("3D Sholl Analysis Visualization", pos="top-middle", c="black")
    else:  # 2D
        for r in radii:
            plotter += Circle(pos=center, r=r).c("gray").alpha(0.1)
        segs = load_branches(dendrite_df, ("x_proj","y_proj"))
        for p1, p2 in segs:
            plotter += Line(p1, p2, c="green", lw=5)
        pts = [(row['x_proj'], row['y_proj']) for _, row in spine_df.iterrows()]
        if len(pts):
            plotter += Points(pts, r=5, c="red")
        plotter += Text2D("2D Sholl Analysis Visualization", pos="top-middle", c="black")
    plotter.show()

# ========================= Feature export =======================
def save_features(dendrite_df, spine_df, soma_center, max_radius, radius_step, out_path, mode):
    radii = np.arange(radius_step, max_radius + radius_step, radius_step)
    res = {"radius": radii}
    cols = ("x","y","z") if mode == "3D" else ("x_proj","y_proj")
    prefix = "spheroid" if mode == "3D" else "circle"
    
    # spheroid (<= r)
    path_per_radius = dendrite_path_distance_spheroid(dendrite_df, soma_center, max_radius, radius_step, cols)
    res[f"dendrite path distance in each {prefix}"] = [path_per_radius[r] for r in radii]

    cnt_per_radius = spine_number_in_spheroid(spine_df, soma_center, max_radius, radius_step, cols)
    res[f"spine number in each {prefix}"] = [cnt_per_radius[r] for r in radii]

    dens1 = spine_density_per_radius(dendrite_df, spine_df, soma_center, max_radius, radius_step, cols)
    res[f"spine density of each {prefix}"] = [dens1[r] for r in radii]

    dens1_alt = spine_density_cnt_over_radius(spine_df, soma_center, max_radius, radius_step, cols)
    res[f"radial spine density of each {prefix}"] = [dens1_alt[r] for r in radii]

    # placeholders then append sphere values
    for k in ["dendrite path distance in each sphere", "spine number in each sphere", "spine density of each sphere", "radial spine density of each sphere"]:
        res[k] = [-1]

    # sphere (r..r+step)
    path_per_sphere = to_spheres(path_per_radius)
    res["dendrite path distance in each sphere"] += [path_per_sphere[r] for r in radii[:-1]]

    cnt_per_sphere = to_spheres(cnt_per_radius)
    res["spine number in each sphere"] += [cnt_per_sphere[r] for r in radii[:-1]]

    dens3 = {}
    for r in radii[:-1]:
        denom = path_per_sphere[r]
        dens3[r] = 0.0 if denom == 0 else cnt_per_sphere[r] / denom
    res["spine density of each sphere"] += [dens3[r] for r in radii[:-1]]

    dens2 = {r: (cnt_per_sphere[r] / radius_step) for r in radii[:-1]}
    res["radial spine density of each sphere"] += [dens2[r] for r in radii[:-1]]

    df = pd.DataFrame(res)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with pd.ExcelWriter(out_path) as w:
        df.to_excel(w, index=False)
        
def pick_normal_when_no_axon(dendrite_df, soma_center_3d):
    # Prefer direction from soma to farthest direct child
    soma_row = dendrite_df[dendrite_df['parent'] == -1]
    if len(soma_row) == 1:
        soma_n = soma_row['n'].values[0]
        children = dendrite_df[dendrite_df['parent'] == soma_n]
        if len(children) > 0:
            # farthest direct child of soma
            child_xyz = children[['x','y','z']].to_numpy()
            dists = np.linalg.norm(child_xyz - np.array(soma_center_3d), axis=1)
            best_child = child_xyz[dists.argmax()]
            N = best_child - np.array(soma_center_3d)
            if np.linalg.norm(N) > 1e-8:
                return N

def sholl_pipline(swc, dendrite, spine, radius_step, mode, out_path):
    # soma center (root)
    soma_center_3d = dendrite[dendrite["parent"] == -1][['x','y','z']].values.tolist()[0]

    if mode == "2D":
        # determine plane by soma -> nearest axon child (as in original 2D script)
        axon = swc[(swc["type"] == 1) | (swc["type"] == 2)]
        root_node = dendrite.index[dendrite['parent'] == -1]
        root_n = dendrite.loc[root_node, 'n'].values[0]
        axon_children = axon[axon['parent'] == root_n][['x','y','z']].to_numpy()
        
        if len(axon_children) > 0:
            axon_child = axon_children[0]
            N = axon_child - soma_center_3d
        else:
            # no axon: fallback normal
            N = pick_normal_when_no_axon(dendrite, soma_center_3d)            
        a, b, c = N
        d = -(a * soma_center_3d[0] + b * soma_center_3d[1] + c * soma_center_3d[2])
        plane = (a, b, c, d)
        # project and attach x_proj/y_proj
        dend_xyz = dendrite[['x','y','z']].to_numpy()
        spine_xyz = spine[['x','y','z']].to_numpy()
        _, dend_2d = swc_to_projected_area_on_plane(dend_xyz, plane)
        _, spine_2d = swc_to_projected_area_on_plane(spine_xyz, plane)
        dendrite[['x_proj','y_proj']] = dend_2d
        spine[['x_proj','y_proj']] = spine_2d
        soma_center = dendrite[dendrite['parent'] == -1][['x_proj','y_proj']].values.tolist()[0]
        cols = ("x_proj","y_proj")
        max_r = max_radius_by_points(dendrite, soma_center, radius_step, cols)
    else:
        soma_center = soma_center_3d
        cols = ("x","y","z")
        max_r = max_radius_by_points(dendrite, soma_center, radius_step, cols)


    save_features(dendrite, spine, soma_center, max_r, radius_step, out_path, mode)
    
def sort_key(key):
    name = key[:-4]  # strip extension
    parts = name.split('_')
    last_num = int(parts[-1])
    sample = "_".join(parts[:-1])
    return (sample, last_num)

if __name__ == '__main__':
    INPUT_DIR = r"D:\DATA\002_Zhaohu\analysis_results\spine\data\spine_warp_1um"
    WORK_ROOT = r"D:\DATA\002_Zhaohu\analysis_results\spine"
    STEPS = [10, 20, 25]

    os.makedirs(WORK_ROOT, exist_ok=True)
    OUT_ANNOT = os.path.join(WORK_ROOT,'data', 'spine_warp_1um_annotated')
    TEMP_DIR = os.path.join(WORK_ROOT,'data', 'dendrite_temp')
    OUT_2D = os.path.join(WORK_ROOT, 'sholl_results_2D')
    OUT_3D = os.path.join(WORK_ROOT, 'sholl_results_3D')
    OUT_XLSX = os.path.join(WORK_ROOT, 'spine_order_layer_analysis.xlsx')
    os.makedirs(OUT_ANNOT, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(OUT_2D, exist_ok=True)
    os.makedirs(OUT_3D, exist_ok=True)
    res_dict = {}

    input_list = os.listdir(INPUT_DIR)
    sorted_keys = sorted(input_list, key=sort_key)

    for f in sorted_keys:
        if os.path.exists(os.path.join(TEMP_DIR, os.path.basename(f))):
            continue
        print(f)
        
        # 1. annotation
        output_path = os.path.join(OUT_ANNOT, os.path.basename(f).replace("swc", "csv"))
        swc = read_swc(os.path.join(INPUT_DIR, os.path.basename(f)))       
        swc = add_branch_level(swc, os.path.join(TEMP_DIR, os.path.basename(f))) 
        swc['branch_level'] = swc['branch_level'] + 1
        swc = annotate(swc)
        node_save_swc(swc, output_path)
        
        soma_region = swc[swc["parent"] == -1]["region"].values[0]
        if not (soma_region.startswith("MOs") or soma_region.startswith("Secondary motor area")): 
            print(soma_region)
            continue
        # 2. order layer analysis
        neuron = nm.load_morphology(os.path.join(TEMP_DIR, f.replace("csv", "swc")))
        dendrite = swc[(swc["type"] == 3) | (swc["type"] == 1)].copy()
        spine = swc[swc['type'] == 0].copy()
        data_dict = result_gather(neuron, swc, dendrite, spine, f)
        for k, v in data_dict.items():
            if k not in res_dict:
                res_dict[k] = []
            res_dict[k].append(v)

        save_excel(res_dict, OUT_XLSX)
        
        # 3. sholl
        for radius_step in STEPS:
            mode = "2D"
            base = os.path.basename(f).replace("swc", "xlsx")
            out_path = os.path.join(OUT_2D, str(radius_step), base)
            sholl_pipline(swc, dendrite, spine, radius_step, mode, out_path)
            
            mode = "3D"
            base = os.path.basename(f).replace("swc", "xlsx")
            out_path = os.path.join(OUT_3D, str(radius_step), base)
            sholl_pipline(swc, dendrite, spine, radius_step, mode, out_path)
        
    shutil.rmtree(TEMP_DIR)