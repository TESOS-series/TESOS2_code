# Morphometric analysis

Scripts summarize **soma, axon, dendrite, and spine** geometry and topology from **SWC** or intermediate tables, exporting spreadsheets for group comparisons or plotting.

## Files

| File | Role |
|------|------|
| `soma_summary.py` | Soma-level metrics. |
| `analysis_axon_summary.py` | Axon morphology summary. |
| `analysis_dendrite.py` | Dendrite geometry (length, branching, etc.) using `vedo` and 3D ops. |
| `analysis_dendrite_summary.py` | Aggregate dendrite statistics for export. |
| `analysis_spine.py` | Spine-related metrics. |

## Dependencies

- Common: `numpy`, `pandas`, `vedo`, `scipy`  
- Scripts use `from swc_processing import read_swc`, etc.—configure `PYTHONPATH` accordingly.

## Notes

- Input paths often mirror in-house layouts; point them to your **`analysis_results`** or raw data.  
- Typical workflow: export CSV/stats here, then publication figures in `plotting/`.
