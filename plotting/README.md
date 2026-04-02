# Plotting

**2D/3D** scripts for **retrograde** labeling and terminal-region views, exporting SVG/rasters for overlay with **atlas annotation** volumes.

## Files

| File | Role |
|------|------|
| `retro_visualization.py` | **Coronal** overlays: CSV point clouds (e.g. WT/AD) + atlas labels (TIFF/NRRD) → coronal SVGs, dual-color merge, etc. Column convention: AP=x, ML=z, DV=y (µm). |
| `retro_3D_visualization.py` | **3D** retrograde visualization. |
| `neuron_plot_2D.py` | Neuron **2D** projections / schematics. |
| `neuron_terminal_region_plot.py` | **Terminal-region** distribution or summary plots. |

## Dependencies

- `numpy`, `pandas`, `matplotlib`  
- `scikit-image`, `tifffile`; optional NRRD readers  
- Set **annotation path**, voxel **RES_UM**, **bregma**-related coordinates where applicable.

## Notes

- Edit **paths and column constants** at the top of each file for your CSVs and atlas assets.  
- `retro_visualization.py` documents the coordinate system and export contract in its module docstring—read the header before changing parameters.
