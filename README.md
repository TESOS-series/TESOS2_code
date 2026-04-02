[![Paper](https://img.shields.io/badge/paper-link-lightgrey.svg?style=flat&logo=readthedocs&logoColor=white)](https://example.com)

# Neuronal morphology & projection analysis

**SWC-centric lab pipelines** for atlas-based region annotation, morphometrics, and figures. Optional hooks for registration (**mBrainAligner**) are included—replace hard-coded paths and install upstream tools as needed.

---

## Table of contents

- [About](#about)
- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Typical workflow](#typical-workflow)
- [Citations](#citations)
- [Contributing](#contributing)

---

## About

This repository packages internal workflows around **SWC neuronal morphology**: coordinate I/O, region labeling, statistical summaries, and publication-style plotting. It is **not** a single installable package—scripts are organized by topic; each folder has its own `README.md` with dependencies and usage notes.

> [!IMPORTANT]
> Replace **absolute paths** and **cluster / scheduler settings** (e.g. Slurm) before running on your system.

---

## Repository structure

| Directory (click to open) | Scope | Details |
|:--|:--|:--|
| [`swc_processing/`](swc_processing/) | Core preprocessing & atlas labeling | Read/write SWC, rescale and reorient to atlas space, infer voxel/um from sidecars when available, split neurons by structure or layer, label coordinates with atlas region names and hierarchy, mirror hemispheres for consistency, and coordinate post-warp cleanup. Required atlas volumes/tables are not included in this repository; please provide them locally. |
| [`spine_alignment/`](spine_alignment/) | Confocal spine traces -> whole-cell SWC | Aligns confocal spine traces with whole-neuron SWC from the same cells: shared preprocessing (crop, scale), spine-scale rigid/refined alignment, then match-quality metrics on resampled trees and point-to-branch distances (CSV summaries; optional 3D preview). |
| [`registration/`](registration/) | Image registration → SWC in atlas space (optional) | Uses mBrainAligner's whole-brain/multimodal image registration to align experimental volumes to a reference atlas, then applies that warp at the SWC level so neurite coordinates sit in the same atlas frame (neuron-, soma-, or spine-centric modes). Batch/Slurm wrappers still need your templates, markers, and cluster modules. |
| [`analysis/`](analysis/) | Morphometrics & summary tables | Quantifies soma, axon, dendrite, and spine structure from SWC or derived tables and writes spreadsheet-friendly outputs for group comparisons, typically before custom plotting. |
| [`plotting/`](plotting/) | Atlas-aware publication figures | Retrograde-style 2D/3D views with atlas overlays, schematic neuron projections, and terminal-region summaries; outputs such as SVG with explicit um/bregma/axis conventions documented alongside the code. |


---

## Requirements

- **Python 3** with `numpy`, `pandas`, `scipy`, `matplotlib` (most scripts); optional `vedo`, `SimpleITK`, `scikit-learn`, etc.
- **Atlases** — supply your own label volumes and set paths in scripts or via environment variables (see `swc_processing/` README).
- **Optional stacks** — compiled **mBrainAligner** for [`registration/`](registration/)

See each subdirectory `README.md` for exact imports and versions.

---

## Typical workflow

```text
Raw SWC
    → swc_processing (preprocess / annotate / split)
    → spine_alignment (confocal spine traces ↔ whole-cell SWC)
    → registration (align to atlas)
    → analysis / plotting (statistics & figures)
```
![alt text](a0bb2907ca56e0d5b55d58c816e78be1.jpg)
---

## Citations

This repo provides **glue scripts** only. If you use **mBrainAligner** resources, cite the original papers (see the linked module READMEs below):


| Topic | Where to cite (click to open) |
|:--|:--|
| mBrainAligner | [`registration/README.md`](registration/README.md) |


---

## Contributing

Issues and pull requests to improve documentation, portability, and path configurability are welcome.