# Brain registration & SWC warping (mBrainAligner)

Scripts to batch-call **`swc_registration`** from the **[mBrainAligner](https://github.com/Vaa3D/vaa3d_tools/tree/master/hackathon/mBrainAligner)** toolchain on a cluster, registering neuron **SWC** files (and soma/spine modes) into a **reference atlas** space. Defaults assume Slurm (`srun`); adapt for local runs or other schedulers.

## Files

| File | Role |
|------|------|
| `batch_run_swc_warp.py` | Batch-submit `run_swc_warp.sh` by sample and mode (`neuron` / `soma` / `spine`). |
| `run_swc_warp.sh` | Invokes `swc_registration` with RPM markers, FFD, resampling, template sizes; includes example `module load` (gcc, CUDA, OpenCV, etc.). |
| `run_global.sh` / `run_local.sh` | Global / local registration step examples. |
| `sbatch_run_registration.sh` | Slurm array/batch example. |
| `mBrainAligner/README.txt` | Upstream download link and citation note (English). |

## Dependencies & usage

- **mBrainAligner** built per upstream instructions; templates, markers, FFD grids, etc. must match paths inside `run_swc_warp.sh`.  
- Replace **cluster roots**, `work_dir`, `input_dir` with your layout.  
- Batch example: `python batch_run_swc_warp.py <mode> <sample1> [sample2 ...]` with `mode` ∈ `neuron`, `soma`, `spine`.  
- Parameter meanings are documented in the header of `run_swc_warp.sh`.

## Citation

- **Code & docs:** [Vaa3D — mBrainAligner](https://github.com/Vaa3D/vaa3d_tools/tree/master/hackathon/mBrainAligner)  
- **Paper:** Qu, L., Li, Y., Xie, P., Liu, L., Wang, Y., Wu, J., Liu, Y., Wang, T., Li, L., Guo, K., Wan, W., Ouyang, L., Xiong, F., Kolstad, A. C., Wu, Z., Xu, F., Zheng, T., Gong, H., Luo, Q., Bi, G., … Peng, H. (2022). Cross-modal coherent registration of whole mouse brains. *Nature Methods*, 19(1), 111–118. [https://doi.org/10.1038/s41592-021-01334-w](https://doi.org/10.1038/s41592-021-01334-w)
