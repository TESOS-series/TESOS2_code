"""
Module Name: soma_summary
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Collect soma coordinates and region metadata from folders of annotated SWC CSVs, filter by criteria,
    and write JSON summaries for population-level soma maps.

Functions:
    - sort_key: Filename sort for multi-part neuron IDs.
    - extrat_all_soma: Build a DataFrame of soma rows across files.

Usage:
    Run with folder_path (and optional argv) to emit aggregated soma tables/JSON.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

from swc_processing import read_swc, save_swc
import os
import pandas as pd
import json
import sys
def sort_key(key):
    name = key[:-4]  # strip extension
    parts = name.split('_')
    last_num = int(parts[-1])
    sample = "_".join(parts[:-1])
    return (sample, last_num)

def extrat_all_soma(folder_path):
    """
    Extract soma coordinates and general region information for each neuron in a folder of SWC files.

    Parameters:
    ----------
    folder_path : str
        Path to the folder containing SWC files in CSV format.
    
    Returns:
    -------
    tuple
        - soma_df : pd.DataFrame
          DataFrame containing soma information with columns ['neuron_name', 'x', 'y', 'z', 'general_region']. 

    Notes:
    -----
    - The function reads each SWC file in the specified folder, extracts the soma node coordinates,
      and only keeps those in the "SC" region.
    - The resulting DataFrame is used to track and visualize soma locations across neurons.
    """
    all_points = []
    
    all_file = os.listdir(folder_path)


    all_file = sorted(all_file, key=sort_key)
    
    for filename in all_file:
        if filename.endswith('.csv') and not filename.startswith('soma'):
            file_path = os.path.join(folder_path, filename)
            df = read_swc(file_path, ori_swc=False)
            
            # Extract the first soma point (node type 1)
            soma_point = df[df['type'] == 1]
            
            for soma in soma_point.iterrows():
                soma = soma[1]
                
                # Optional filters by region prefix, e.g. MOs
                
                all_points.append({'neuron_name': filename.replace('.csv', ''), 'x': soma['x'], 'y': soma['y'], 'z': soma['z'], 'region': soma["region"], 'LR': soma["LR"], 'path': soma["path"]})
    # Create a DataFrame for all somas
    soma_df = pd.DataFrame(all_points, columns=['neuron_name', 'x', 'y', 'z', 'region', 'LR', 'path'])
    return soma_df

def path_to_list(soma_df):
    list_path_df = soma_df.copy()
    path_split = list_path_df["path"].str.split("|", expand=True)
    path_split.columns = [f'level_{i}' for i in range(path_split.shape[1])]
    list_path_df = pd.concat([list_path_df.drop(columns=['path']), path_split], axis=1)
    return list_path_df, path_split.shape[1]

def count_soma(soma_df, count_level=6):
    """
    Count the number of somas in each region.

    Parameters:
    ----------
    soma_df : pd.DataFrame
        DataFrame containing soma information with columns ['neuron_name', 'x', 'y', 'z', 'general_region'].

    Returns:
    -------
    dict
        Dictionary with region names as keys and the number of somas in each region as values.
    """
    soma_count = {}
    
    for _, row in soma_df.iterrows():
        if count_level != 0 and row['region'] == 'unknown':
            continue
        level_region = row[f'level_{count_level}']
        # level_region = str(row[f'level_{count_level}']) + "_" + row["LR"]
        if level_region not in soma_count:
            soma_count[level_region] = 0
        soma_count[level_region] += 1
    
    soma_count = dict(sorted(soma_count.items(), key=lambda item: item[1], reverse=True))
    return soma_count

if __name__ == "__main__":
    
    
    annotation_root = r"D:\DATA\002_Zhaohu\analysis_results\neuron\data\all\swc_warp_1um_all_right_annotated"
    output_root     = r"D:\DATA\002_Zhaohu\analysis_results\neuron\data\all\swc_warp_1um_all_right_soma_summary"
    
    if sys.argv.__len__() > 1:
        input_root  = sys.argv[1]
        output_root = sys.argv[2]
    
    
    os.makedirs(output_root, exist_ok=True)
    
    soma_df = extrat_all_soma(annotation_root)
    soma_df, max_level = path_to_list(soma_df)
    soma_df.to_csv(os.path.join(output_root, "soma_annotation.csv"), index=False)
    for i in range(max_level):
        soma_count = count_soma(soma_df,i)
        json.dump(soma_count, open(os.path.join(output_root, f"soma_summary_level_{i}.json"), "w"), indent=4)