# Environment Isolation Strategy (Colab Pro + Future Cluster / Docker)

To avoid dependency conflicts across heterogeneous chemoinformatics, docking, co-folding,
and ADMET tools while keeping the user's laptop lightweight, AssayLoop separates
environments into two cleanly decoupled tiers:

## 1. Core / Layer 1 Analysis & Evaluation Environment (Unified, Pure CPU)
- Used in Stage 1 (ChEMBL RDKit curation and clustering), Stage 3 (bias audit and B0-B3 baselines),
  and Stage 4 (agent sandbox and Layer 1 free analysis environment).
- Contains stable, mutually compatible CPU packages aligned with `registry/tool_registry.yaml`:
  `rdkit`, `chembl_structure_pipeline`, `openbabel`, `plip`, `posebusters`, `biopython`,
  `scikit-learn`, `lightgbm`, `statsmodels`, `pandas`, `pyyaml`, and `pytest`.

## 2. Stage 2 Pre-Run Tool Environments (One Isolated Env per Heavy Tool)
- Heavy docking, co-folding, and ADMET tools (`Uni-Dock/Vina`, `GNINA`, `Boltz-2`,
  `AutoDock4Zn / MetalProGNet`, `ADMET-AI / MapLight+GNN`, `PKSmart`, `SMARTCyp (Java/CDK)`)
  frequently conflict on PyTorch, CUDA, RDKit, OpenBabel, or Java runtimes.
- During the two-week pilot on Google Colab Pro (where Docker-in-Colab is unavailable),
  each tool gets its own pinned install recipe under `configs/envs/tools/` and runs in a
  clean Colab session (or isolated micromamba/venv prefix).
- Once a tool finishes pre-running across the candidate pool, its full outputs
  (scores, 3D poses `.sdf`/`.cif`, ADMET/soft-spot reports, failure status codes,
  uncached per-molecule runtime, and SHA-256 checksums) are persisted to Google Drive
  under `AssayLoop_Data/tool_outputs/<task_id>/<tool_id>/`.
- At evaluation time, the lightweight CPU sandbox reads cached artifacts through clean Python
  interfaces, keeping agent evaluation completely decoupled from GPU runtimes and heavy tool stacks.
- Every pinned recipe recorded here translates directly into Dockerfiles when migrating to
  an institutional GPU cluster or releasing the camera-ready benchmark package.
