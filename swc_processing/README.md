# SWC processing & annotation

Read/write **SWC** morphologies, geometric transforms, structure-aware splitting, and **atlas**-based annotation with post-registration pipelines. **Atlas files are not bundled**—configure paths in code or with environment variables (`ATLAS_ANNOTATION_NRRD`, `ATLAS_VOXEL_COUNT_CSV`; legacy `CCF_*` names still work). Uses `SimpleITK`, `pandas`, etc.

## Scripts

| Script | Role |
|--------|------|
| `swc_processing.py` | Core helpers: `read_swc` / `save_swc`, scaling and flips, atlas-oriented rotations/translations, `extract_resolution` (from `.lyp`, etc.). |
| `annotate_location.py` | Map SWC points to **region abbreviations / hierarchy paths** in the atlas, hemisphere checks, etc. |
| `split_swc.py` | Split whole-neuron SWC into multiple files by rules. |
| `split_layers.py` | Split by type/layer; options for keeping soma, scaling, etc. |
| `split_orders.py` | Alternate split logic (order/type); pick one split script to match your data. |
| `mirror_neuron.py` | Hemisphere mirroring and coordinate consistency (vs reference SWC / atlas space). |
| `after_warp_pipline.py` | Post-warp pipeline (filename keeps the `pipline` spelling). |

## Dependencies

- `pandas`, `numpy`, `SimpleITK` (NRRD atlas I/O)  
- Obtain an **atlas annotation** at the resolution you need; set `scale_factor` and paths accordingly.

## Notes

- Many scripts still contain **machine-specific absolute paths**—replace with your data root.  
- `swc_processing.py` loads the atlas at import; set **`ATLAS_ANNOTATION_NRRD`** (or legacy **`CCF_ANNOTATION_NRRD`**) or edit the default placeholder path. Scripts that need the structure table CSV use **`ATLAS_VOXEL_COUNT_CSV`** (or legacy **`CCF_VOXEL_COUNT_CSV`**) or edit the placeholder.  
- When chaining with `spine_alignment` or `analysis`, keep **coordinate frame and units (e.g. µm)** consistent.
