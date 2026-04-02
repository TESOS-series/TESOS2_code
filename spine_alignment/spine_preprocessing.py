"""
Module Name: spine_preprocessing
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Crop confocal vs reconstruction SWC stacks to a fixed line count, scale each using LYP resolution
    metadata, and export matched 1 µm SWC pairs for spine alignment workflows.

Functions:
    - (Script) Reads globbed confocal/original SWC paths, truncates tails, applies scale_swc, save_swc.

Usage:
    Edit root, output, number, and start_line for your sample; run as a script.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

from swc_processing import read_swc, save_swc, scale_swc, extract_resolution
import pandas as pd
import os
from glob import glob

root = r"D:\DATA\002_Zhaohu\data\250208_8_250617_3\dadian"
output = r"D:\DATA\002_Zhaohu\data\250208_8_250617_3\for_spine"
number     = 1
start_line = 92



# print(glob(f"{root}/*{number}-confocal.swc"))
confocal = glob(f"{root}/*{number}-confocal.swc")[0]
ori = glob(f"{root}/*{number}.swc")[0]

os.makedirs(output,exist_ok=True)

scale_confocal = extract_resolution(confocal.replace(".swc", ".lyp"))
scale_ori = extract_resolution(ori.replace(".swc", ".lyp"))

# scale_confocal = [0.271000, 0.271000, 1.000000]
# scale_ori = [0.713000, 0.713000, 1.500000]

swc_confocal = read_swc(confocal)
swc_ori = read_swc(ori)
confocal_cut = pd.concat([swc_confocal.head(1), swc_confocal.tail(start_line)])
ori_cut = pd.concat([swc_ori.head(1), swc_ori.tail(start_line)])

confocal_cut = scale_swc(confocal_cut,scale_factor=scale_confocal)
ori_cut = scale_swc(ori_cut,scale_factor=scale_ori)

save_swc(confocal_cut, f"{output}/{os.path.basename(confocal)}", ori_swc=True)
save_swc(ori_cut, f"{output}/{os.path.basename(ori)}", ori_swc=True)
