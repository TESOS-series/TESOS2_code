"""
Module Name: batch_run_swc_warp
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    For each sample and SWC file, asynchronously invoke run_swc_warp.sh on Slurm (srun) in neuron,
    soma, or spine mode.

Functions:
    - asynch: Decorator to run a function in a background thread.
    - run_cmd: Execute a shell command asynchronously via os.system.

Usage:
    ``python batch_run_swc_warp.py <mode> <sample_id> ...`` where mode is neuron, soma, or spine.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

import os
from threading import Thread
import sys


def asynch(f):
    """Decorator: run function in a background thread (fire-and-forget)."""
    def wrapper(*args, **kwargs):
        thr = Thread(target=f, args=args, kwargs=kwargs)
        thr.start()

    return wrapper


@asynch
def run_cmd(cmd):
    """Execute shell command with os.system (async)."""
    os.system(cmd)



samples = sys.argv[2:]
mode = sys.argv[1]  # neuron, soma, spine


sh_path = "run_swc_warp.sh"


for sample_name in samples:
    if mode == "soma":
        data_root = f"/GPFS/yuezhifeng_lab_permanent/share/zhaohu_lab/wangjiayu/from_yaojingyi/{sample_name}/soma_25um/"
    elif mode == "neuron":
        data_root = f"/GPFS/yuezhifeng_lab_permanent/share/zhaohu_lab/wangjiayu/from_yaojingyi/{sample_name}/swc_25um/"
    elif mode == "spine":
        data_root = f"/GPFS/yuezhifeng_lab_permanent/share/zhaohu_lab/wangjiayu/from_yaojingyi/{sample_name}/spine_25um/"
    else:
        raise ValueError("WRONG MODE ERROR !!")
    for f in os.listdir(data_root):
        i = f.replace(".swc", "")

        cmd = f'srun -p q_cn,q_fat -c 12 -J warp_{i} -q high {sh_path} {i} {sample_name} {mode}'
        print(cmd)
        run_cmd(cmd)
