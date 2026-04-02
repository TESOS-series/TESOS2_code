# Spine alignment & evaluation

Relates **confocal traces** to **whole-cell SWC** reconstructions at the spine level: preprocessing (crop and scale for alignment) and quantitative **overlap / error** metrics on resampled skeletons.

## Files

| File | Role |
|------|------|
| `spine_preprocessing.py` | Crop dendrite segments from paired confocal / whole-cell SWC, scale via `.lyp` resolution, write to a common folder for comparison. |
| `spine_alignment_single.py` | Per-sample **multi-scale** alignment of spine vs whole-cell SWC (e.g. Open3D), including experiment configs such as `MOVE_DICT`. |
| `spine_alignment_evaluation.py` | Pairwise resampling across two SWC directories (e.g. `spine_1um_split` vs `swc_1um_split`), **cKDTree**-based distance stats → **CSV**; optional `vedo` views. |

## Dependencies

- `numpy`, `pandas`, `scipy`, `open3d` (`spine_alignment_single.py`), `vedo` (optional for evaluation plots)  
- Imports from `swc_processing`: `read_swc`, `save_swc`, `scale_swc`, `extract_resolution`—ensure Python can import that package or equivalent layout.

## Notes

- Edit **ROOT**, I/O folders, resampling **STEP**, tolerance **TOL**, etc. at the top of each script.  
- Evaluation defaults to outputs like `spine_evaluation.csv` for use with `analysis/`.
