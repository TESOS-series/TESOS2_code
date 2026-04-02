"""
Module Name: analysis_axon_summary
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Summarize axon terminal projections by brain region, segment lengths per region, asymmetry and
    complexity metrics, and export multi-neuron Excel reports from neurom-loaded SWC data.

Functions:
    - project_region_summary, calculate_region_lengths, calculate_end_region_lengths: Regional stats.
    - ratio_of_asymmetrical_branch, mean_segment_length, analyze_neuron_complexity: Morphology metrics.
    - save_neuron_analysis_to_excel: Batch Excel export.

Usage:
    Point folder paths at annotated SWC directories and run the main aggregation loop.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

import numpy as np
import json
import os
from tqdm import tqdm
from swc_processing import read_swc
import neurom as nm
from neurom import features, AXON
import pandas as pd
import itertools
from collections import Counter

def project_region_summary(swc_data, region_column='region'):
    """
    Analyze the projecting regions of neuron terminals (end nodes) for axons.

    Parameters:
    ----------
    swc_data : pd.DataFrame
        DataFrame containing neuron structure information with 'type', 'region', and 'branch_level' columns.

    region_column : str
        Column name for the brain region, default is 'region'
    Returns:
    -------
    tuple
        - axon_region : dict
          Summary of axon terminals by region and region frequencies.
    """
    axon_data = swc_data[swc_data["type"] == 2]
    axon_ends = axon_data[axon_data["node_type"] == "T"]
    if axon_ends.empty:
        axon_region = {}
    else:
        axon_end_regions = dict(Counter(axon_ends[region_column].values).most_common())
        axon_region = {
            "Num_Ends": len(axon_ends),
            "Num_End_Regions": len(set(axon_ends[region_column].values)),
            "Most_Common": list(axon_end_regions.keys())[0],
            "Num_Ends_per_Region": axon_end_regions
        }

    return axon_region

# Calculate ratio of asymmetrical branches in axons
def ratio_of_asymmetrical_branch(neuron, threshold=0.1):
    try:
        asymmetrical_branch = 0
        num_of_b_points = features.get('number_of_forking_points', neuron, neurite_type=AXON)
        partition_asymmetry = features.get('partition_asymmetry', neuron, neurite_type=AXON)
        asymmetrical_branch = sum(b > threshold for b in partition_asymmetry)
        return asymmetrical_branch / num_of_b_points
    except:
        return None
def mean_segment_length(neuron):
    try:
        axon_lengths = features.get('total_length', neuron, neurite_type=AXON)
        num_of_b_points = features.get('number_of_forking_points', neuron, neurite_type=AXON)
        num_of_t_points = features.get('number_of_leaves', neuron, neurite_type=AXON)
        return axon_lengths / (num_of_b_points + num_of_t_points) if (num_of_b_points + num_of_t_points) > 0 else 0
    except:
        return None
def analyze_neuron_complexity(neuron):
    """
    Analyze the structural complexity of a neuron using neurom's features.

    Parameters:
    ----------
    neuron : neurom.Neuron
        A neurom Neuron object representing the morphology of the neuron.

    Returns:
    -------
    dict
        Dictionary of computed complexity metrics including branch levels, lengths, angles, and asymmetry.
    """
    complexity_metrics = {}
    # Check if there are any axons
    if not any(n.type == AXON for n in neuron.neurites):
        return {}
    
    data = features.get('number_of_forking_points', neuron, neurite_type=AXON)
    complexity_metrics['number of its branch points'] = np.mean(data).astype(np.float64)
    
    complexity_metrics['mean segment length'] = mean_segment_length(neuron)
    
    data = features.get('section_tortuosity', neuron, neurite_type=AXON)
    complexity_metrics['mean tortuosity'] = np.mean(data).astype(np.float64)
    
    data = features.get('total_length', neuron, neurite_type=AXON)
    complexity_metrics['axon length'] = np.sum(data).astype(np.float64)
    
    complexity_metrics['ratio of asymmetrical branch'] = ratio_of_asymmetrical_branch(neuron)

    data = features.get('local_bifurcation_angles', neuron, neurite_type=AXON)
    complexity_metrics['mean angle of each neuron'] = np.mean(data).astype(np.float64)
    
    data = features.get('partition_asymmetry', neuron, neurite_type=AXON)
    complexity_metrics['mean partition asymmetry'] = np.mean(data).astype(np.float64)

    return complexity_metrics


def calculate_region_lengths(swc_df, region_column='region', type_column='type'):
    """
    Calculate the total length of neuron segments within each brain region.

    Parameters:
    ----------
    swc_df : pd.DataFrame
        DataFrame containing SWC structure information with 'n', 'x', 'y', 'z', 'parent', and 'region' columns.
        
    region_column : str
        Column name for the brain region, default is 'region'.
        
    type_column : str
        Column name for the neuron segment type, default is 'type'.

    Returns:
    -------
    tuple
        - axon_summary : dict
          Summary of axon segment lengths by region.
    """
    region_lengths = {}

    node_dict = swc_df.set_index('n').to_dict(orient='index')
    for _, row in swc_df.iterrows():
        parent_id = row['parent']
        if parent_id == -1:
            soma_mark = row[region_column]
            continue
        elif parent_id not in node_dict:
            continue
        current_coords = np.array([row['x'], row['y'], row['z']])
        parent_coords = np.array([node_dict[parent_id]['x'], node_dict[parent_id]['y'], node_dict[parent_id]['z']])
        distance = np.linalg.norm(current_coords - parent_coords)

        if row[type_column] != 2:
            continue
        
        current_region = row[region_column]
        parent_region = node_dict[parent_id][region_column]
        if current_region == parent_region:
            region_lengths[current_region] = region_lengths.get(current_region, 0) + distance
        else:
            half_distance = distance / 2
            region_lengths[current_region] = region_lengths.get(current_region, 0) + half_distance
            region_lengths[parent_region] = region_lengths.get(parent_region, 0) + half_distance

    def create_summary(region_lengths):
        sorted_lengths = dict(sorted(region_lengths.items(), key=lambda item: item[1], reverse=True))
        most_common = next(iter(sorted_lengths), None)
        max_length = sorted_lengths[most_common] if most_common else 0
        return {
            'Soma_Region': soma_mark,
            'Most_Common': most_common,
            'Max_Length': max_length,
            'Length_per_Region': sorted_lengths
        }

    axon_data = swc_df[swc_df[type_column] == 2]
    if axon_data.empty:
        axon_summary = {}
    else:
        axon_summary = create_summary(region_lengths)

    return axon_summary

def calculate_end_region_lengths(swc_df, region_column='region', type_column='type'):
    """
    Calculate total axon segment lengths on terminal paths within the terminal region.

    Rules:
    - Only axon segments are counted.
    - For each terminal, trace upward until the first node outside the terminal region.
    - If a segment crosses the region boundary, count half its length and stop.
    """
    axon_data = swc_df[swc_df[type_column] == 2]
    axon_ends = axon_data[axon_data["node_type"] == "T"]
    if axon_ends.empty:
        return {}

    region_lengths = {}
    counted_segments = set()

    node_dict = swc_df.set_index('n').to_dict(orient='index')
    soma_rows = swc_df[swc_df['parent'] == -1]
    soma_mark = soma_rows[region_column].values[0] if not soma_rows.empty else None

    for _, end_row in axon_ends.iterrows():
        target_region = end_row[region_column]
        current_id = end_row['n']
        visited = set()

        while True:
            if current_id in visited:
                break
            visited.add(current_id)

            current_node = node_dict.get(current_id)
            if current_node is None:
                break
            parent_id = current_node['parent']
            if parent_id == -1 or parent_id not in node_dict:
                break
            if current_node[type_column] != 2:
                break

            parent_node = node_dict[parent_id]
            current_region = current_node[region_column]
            parent_region = parent_node[region_column]

            current_coords = np.array([current_node['x'], current_node['y'], current_node['z']])
            parent_coords = np.array([parent_node['x'], parent_node['y'], parent_node['z']])
            distance = np.linalg.norm(current_coords - parent_coords)

            seg_key = (current_id, parent_id)
            if current_region == target_region and parent_region == target_region:
                if seg_key not in counted_segments:
                    region_lengths[target_region] = region_lengths.get(target_region, 0) + distance
                    counted_segments.add(seg_key)
                current_id = parent_id
                continue

            if current_region == target_region and parent_region != target_region:
                if seg_key not in counted_segments:
                    region_lengths[target_region] = region_lengths.get(target_region, 0) + distance / 2
                    counted_segments.add(seg_key)
                break

            break

    def create_summary(region_lengths):
        sorted_lengths = dict(sorted(region_lengths.items(), key=lambda item: item[1], reverse=True))
        most_common = next(iter(sorted_lengths), None)
        max_length = sorted_lengths[most_common] if most_common else 0
        return {
            'Soma_Region': soma_mark,
            'Most_Common': most_common,
            'Max_Length': max_length,
            'Length_per_Region': sorted_lengths
        }

    if not region_lengths:
        return {}

    return create_summary(region_lengths)

def save_neuron_analysis_to_excel(neuron_data, output_excel_path):
    """
    Save neuron analysis results into an Excel file with multiple sheets for end direction,
    region analysis, region lengths, and complexity metrics.

    Parameters:
    ----------
    neuron_data : dict
        Dictionary containing neuron analysis results with keys for each analysis type.
        
    output_excel_path : str
        File path for the output Excel file.

    Returns:
    -------
    str
        Path to the saved Excel file.
    """
    Axon_End_Region = []
    Axon_End_Region_Lengths = []
    Complexity, Axon_Region_Lengths = [], []

    for neuron_id, neuron_info in neuron_data.items():
        Axon_End_Region_row = {"Neuron_ID": neuron_id}
        Complexity_row = {"Neuron_ID": neuron_id}
        Axon_Region_Lengths_row = {"Neuron_ID": neuron_id}
        Axon_End_Region_Lengths_row = {"Neuron_ID": neuron_id}
        
        # Populate end direction, region, complexity, and region lengths information
        for feature, value in neuron_info["Axon_End_Region"].items():
            if feature == "Num_Ends_per_Region":
                for region, num_ends in value.items():
                    Axon_End_Region_row[f"{region}"] = num_ends
            else:
                Axon_End_Region_row[feature] = value

        for feature, value in neuron_info["Axon_Region_Lengths"].items():
            if feature == "Length_per_Region":
                for region, length in value.items():
                    Axon_Region_Lengths_row[f"{region}"] = length
            else:
                Axon_Region_Lengths_row[feature] = value

        for feature, value in neuron_info["Axon_End_Region_Lengths"].items():
            if feature == "Length_per_Region":
                for region, length in value.items():
                    Axon_End_Region_Lengths_row[f"{region}"] = length
            else:
                Axon_End_Region_Lengths_row[feature] = value

        for feature, value in neuron_info["Complexity"].items():
            Complexity_row[feature] = value

        Axon_End_Region.append(Axon_End_Region_row)        
        Complexity.append(Complexity_row)
        Axon_Region_Lengths.append(Axon_Region_Lengths_row)
        Axon_End_Region_Lengths.append(Axon_End_Region_Lengths_row)
        
        # Convert to DataFrame
    Axon_End_Region_df = pd.DataFrame(Axon_End_Region)
    no_sort_axon = Axon_End_Region_df.columns[:5]
    sort_axon = sorted(Axon_End_Region_df.columns[5:])
    Axon_End_Region_df = Axon_End_Region_df[no_sort_axon.tolist() + sort_axon]

    Axon_End_Region_Lengths_df = pd.DataFrame(Axon_End_Region_Lengths)
    no_sort_axon = Axon_End_Region_Lengths_df.columns[:4]
    sort_axon = sorted(Axon_End_Region_Lengths_df.columns[4:])
    Axon_End_Region_Lengths_df = Axon_End_Region_Lengths_df[no_sort_axon.tolist() + sort_axon]

    Axon_Region_Lengths_df = pd.DataFrame(Axon_Region_Lengths)
    no_sort_axon = Axon_Region_Lengths_df.columns[:4]
    sort_axon = sorted(Axon_Region_Lengths_df.columns[4:])
    Axon_Region_Lengths_df = Axon_Region_Lengths_df[no_sort_axon.tolist() + sort_axon]
    
    Complexity_df = pd.DataFrame(Complexity)

    # Convert data to DataFrames and save to Excel
    with pd.ExcelWriter(output_excel_path) as writer:
        Axon_End_Region_df.to_excel(writer, sheet_name='Axon_End_Region', index=False)
        Axon_End_Region_Lengths_df.to_excel(writer, sheet_name='Axon_End_Region_Lengths', index=False)
        Axon_Region_Lengths_df.to_excel(writer, sheet_name='Axon_Region_Lengths', index=False)
        Complexity_df.to_excel(writer, sheet_name='Complexity', index=False)

    return output_excel_path


if __name__ == "__main__":
    input_root = r'D:\DATA\002_Zhaohu\analysis_results\neuron\data\swc_warp_1um_right'
    annotate_root = r'D:\DATA\002_Zhaohu\analysis_results\neuron\data\swc_warp_1um_annotated'
    json_out_path = r"D:\DATA\002_Zhaohu\analysis_results\neuron\axon_summary.json"
    
    summary = {}

    # Sorting neuron files by a custom sort key for orderly processing
    input_list = os.listdir(input_root)
    def sort_key(key):
        name = key[:-4]  # strip extension
        parts = name.split('_')
        # trailing token is numeric id
        last_num = int(parts[-1])
        # remainder is sample name
        sample = "_".join(parts[:-1])
        return (sample, last_num)

    sorted_keys = sorted(input_list, key=sort_key)
    
    for f_name in sorted_keys:    
        print(f_name)
        swc_summary = {}
        neuron = nm.load_morphology(os.path.join(input_root, f_name))
        swc_data = read_swc(os.path.join(annotate_root, f_name.replace("swc", "csv")), ori_swc=False)
        soma_region = swc_data[swc_data["parent"] == -1]["region"].values[0]
        if not (soma_region.startswith("MOs") or soma_region.startswith("Secondary motor area")): 
            continue

        # Analyze neuron features
        axon_region = project_region_summary(swc_data, region_column="region_LR")  # use region_LR for L/R split regions
        complexity_metrics = analyze_neuron_complexity(neuron)
        axon_lengths = calculate_region_lengths(swc_data, region_column="region_LR")
        axon_end_region_lengths = calculate_end_region_lengths(swc_data, region_column="region_LR")

        swc_summary.update({
            "Axon_End_Region": axon_region,
            "Axon_End_Region_Lengths": axon_end_region_lengths,
            "Axon_Region_Lengths": axon_lengths,
            "Complexity": complexity_metrics
        })
        
        summary[f_name.replace(".swc", '')] = swc_summary

        # Save the summary to JSON
        with open(json_out_path, "w") as f:
            json.dump(summary, f, indent=4)

    # Save the JSON data to an Excel file
    save_neuron_analysis_to_excel(summary, json_out_path.replace(".json", ".xlsx"))
