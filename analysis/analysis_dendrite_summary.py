"""
Module Name: analysis_dendrite_summary
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Aggregate dendrite terminal regions and path lengths per brain region from annotated SWC tables,
    then write combined Excel summaries across neurons.

Functions:
    - project_region_summary: Count dendrite ends by region.
    - calculate_region_lengths: Sum segment length per region.
    - save_neuron_analysis_to_excel: Export batch tables.

Usage:
    Configure input/output folders in the script main section and run over neuron folders.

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
import pandas as pd
from collections import Counter

def project_region_summary(swc_data, region_column='region'):
    """
    Analyze the projecting regions of neuron terminals (end nodes) for dendrites.

    Parameters:
    ----------
    swc_data : pd.DataFrame
        DataFrame containing neuron structure information with 'type', 'region', and 'branch_level' columns.

    region_column : str
        Column name for the brain region, default is 'region'
    Returns:
    -------
    tuple
        - dendrite_region : dict
          Summary of dendrite terminals by region and region frequencies.
    """

    dendrite_data = swc_data[swc_data["type"].isin([3, 4])]
    dendrite_ends = dendrite_data[dendrite_data["node_type"] == "T"]
    if not dendrite_ends.empty:
        dendrite_end_regions = dict(Counter(dendrite_ends[region_column].values).most_common())
    dendrite_region = {
        "Num_Ends": len(dendrite_ends),
        "Num_End_Regions": len(set(dendrite_ends[region_column].values)),
        "Most_Common": list(dendrite_end_regions.keys())[0],
        "Num_Ends_per_Region": dendrite_end_regions
    }

    return dendrite_region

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
        - dendrite_summary : dict
          Summary of dendrite segment lengths by region.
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
        
        if (row[type_column] != 3) & (row[type_column] != 4):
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

    dendrite_summary = create_summary(region_lengths)

    return dendrite_summary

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
    Dendrite_End_Region = []
    Dendrite_Region_Lengths = []

    for neuron_id, neuron_info in neuron_data.items():
        Dendrite_End_Region_row = {"Neuron_ID": neuron_id}
        Dendrite_Region_Lengths_row = {"Neuron_ID": neuron_id}

        # Populate end direction, region, complexity, and region lengths information
        for feature, value in neuron_info["Dendrite_End_Region"].items():
            if feature == "Num_Ends_per_Region":
                for region, num_ends in value.items():
                    Dendrite_End_Region_row[f"{region}"] = num_ends
            else:
                Dendrite_End_Region_row[feature] = value

        for feature, value in neuron_info["Dendrite_Region_Lengths"].items():
            if feature == "Length_per_Region":
                for region, length in value.items():
                    Dendrite_Region_Lengths_row[f"{region}"] = length
            else:
                Dendrite_Region_Lengths_row[feature] = value

        Dendrite_End_Region.append(Dendrite_End_Region_row)
        Dendrite_Region_Lengths.append(Dendrite_Region_Lengths_row)
        
        # Convert to DataFrame
    Dendrite_End_Region_df = pd.DataFrame(Dendrite_End_Region)
    no_sort_dendrite = Dendrite_End_Region_df.columns[:5]
    sort_dendrite = sorted(Dendrite_End_Region_df.columns[5:])
    Dendrite_End_Region_df = Dendrite_End_Region_df[no_sort_dendrite.tolist() + sort_dendrite]
    
    Dendrite_Region_Lengths_df = pd.DataFrame(Dendrite_Region_Lengths)
    no_sort_dendrite = Dendrite_Region_Lengths_df.columns[:4]
    sort_dendrite = sorted(Dendrite_Region_Lengths_df.columns[4:])
    Dendrite_Region_Lengths_df = Dendrite_Region_Lengths_df[no_sort_dendrite.tolist() + sort_dendrite]

    # Convert data to DataFrames and save to Excel
    with pd.ExcelWriter(output_excel_path) as writer:
        Dendrite_End_Region_df.to_excel(writer, sheet_name='Dendrite_End_Region', index=False)
        Dendrite_Region_Lengths_df.to_excel(writer, sheet_name='Dendrite_Region_Lengths', index=False)

    return output_excel_path


if __name__ == "__main__":
    input_root = r'D:\DATA\002_Zhaohu\analysis_results\neuron\data\swc_warp_1um'
    annotate_root = r'D:\DATA\002_Zhaohu\analysis_results\neuron\data\swc_warp_1um_annotated'
    json_out_path = r"D:\DATA\002_Zhaohu\analysis_results\neuron\dendrite_summary.json"
    
    summary = {}

    # Sorting neuron files by a custom sort key for orderly processing
    input_list = [f for f in os.listdir(annotate_root) if f.endswith('.csv')]
    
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
        swc_data = read_swc(os.path.join(annotate_root, f_name), ori_swc=False)
        soma_region = swc_data[swc_data["parent"] == -1]["region"].values[0]
        if not (soma_region.startswith("MOs") or soma_region.startswith("Secondary motor area")): 
            continue

        # Analyze neuron features
        dendrite_region = project_region_summary(swc_data, region_column="region_LR")  # use region_LR for L/R split regions
        dendrite_lengths = calculate_region_lengths(swc_data, region_column="region_LR")

        swc_summary.update({
            "Dendrite_End_Region": dendrite_region,
            "Dendrite_Region_Lengths": dendrite_lengths,
        })
        
        summary[f_name.replace(".csv", '')] = swc_summary

        # Save the summary to JSON
        with open(json_out_path, "w") as f:
            json.dump(summary, f, indent=4)

    # Save the JSON data to an Excel file
    save_neuron_analysis_to_excel(summary, json_out_path.replace(".json", ".xlsx"))
