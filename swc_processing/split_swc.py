"""
Module Name: split_swc
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Split each whole-neuron SWC into compartment-specific files (soma, axon, dendrite, spine) using
    SWC type codes and rebuild_swc_ids for contiguous indexing.

Functions:
    - split_swc: Read one folder of .swc files and write *_soma.swc, *_axon.swc, etc.

Usage:
    Set input_root and output_root under ``if __name__ == '__main__'`` and run.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

from swc_processing import read_swc, save_swc, rebuild_swc_ids
import os
import pandas as pd

def split_swc(input_root, output_root):
    os.makedirs(output_root, exist_ok=True) 
    for f in os.listdir(input_root):
        file_path = os.path.join(input_root, f)  # Full path to the input file
        output_path = os.path.join(output_root, f)  # Path for saving output files
        print(f"Processing file: {f}")
        
        # Skip non-SWC files
        if not f.endswith(".swc"):
            continue
        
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


if __name__ == "__main__":
    # Define the root directories for input SWC files and output processed files
    input_root =  r"D:\DATA\002_Zhaohu\data\250208-4-m2-250328-1\spine_warp_1um"
    output_root = r"D:\DATA\002_Zhaohu\data\250208-4-m2-250328-1\spine_warp_1um_split"

    split_swc(input_root, output_root)