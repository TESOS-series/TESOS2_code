"""
Module Name: after_warp_pipline
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Post-registration pipeline: resample warped 25 µm SWC to 1 µm, optionally adjust radii per modality,
    then run annotate_location (and soma_summary for soma mode).

Functions:
    - (Script) Iterates samples and subprocess-calls annotate_location.py and soma_summary.py.

Usage:
    Edit samples, sample_type (swc/soma/spine), and data_root; run as a script.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

import os
import sys
import subprocess
from swc_processing import read_swc, save_swc, scale_swc, scale_swc_r


samples = ["250208-4-m2-250328-1"]
sample_type = "spine" #swc,soma,spine

data_root = r"D:\DATA\002_Zhaohu\data"

for sample in samples:
    warp_25um = f"{data_root}/{sample}/{sample_type}_warp_25um"
    warp_1um = f"{data_root}/{sample}/{sample_type}_warp_1um"
    annotation = f"{data_root}/{sample}/{sample_type}_warp_1um_annotated"

    os.makedirs(warp_1um, exist_ok=True)
    for f in os.listdir(warp_25um):
        if not f.endswith(".swc"):
            continue
        file_path = os.path.join(warp_25um, f)
        swc_data = read_swc(file_path)
        swc_data = scale_swc(swc_data, scale_factor = 25)
        if sample_type == "spine":
            swc_data = scale_swc_r(swc_data, scale_factor = 25)
        else:
            swc_data = scale_swc_r(swc_data, scale_factor = 5)
        save_swc(swc_data, f"{warp_1um}/{f}")
    
    subprocess.run(["python", "annotate_location.py", warp_1um, annotation])

    if sample_type == "soma":
        soma_summary = f"{data_root}/{sample}/soma_summary"
        os.makedirs(soma_summary, exist_ok=True)
        subprocess.run(["python", "soma_summary.py", annotation, soma_summary])