# AssayLoop

**Can wet-lab feedback improve an AI agent's molecular screening decisions under a tight 40-compound budget?**

AssayLoop is a controlled replay benchmark for evaluating iterative, wet-lab-feedback-driven screening in drug discovery. During the two-week pilot phase, it focuses on three distinct tasks:

- **T1 (`t1_mmp8`)**: RetroDMTA · MMP8 (`pIC50 ↑`, 430 compounds, catalytic Zn²⁺/Ca²⁺ metalloprotease)
- **T2 (`t2_fxa`)**: RetroDMTA · FXa (`pKi ↑`, 1,015 compounds, 15 chemical series with sparse high-yield pockets)
- **T5 (`t5_openadmet_hlm`)**: OpenADMET–ExpansionRx · HLM CLint (`mL/min/kg ↓`, 1,010 test (782 exact + 228 restored censored) + 3,759 early exact train)

## Architecture: Code in GitHub, Data & Artifacts in Google Drive, Compute in Colab

- **Code & Configs (GitHub)**: Reusable library logic lives in `src/assayloop/`, declarative parameters in `configs/`, CLI entrypoints in `scripts/`, and paper-grade audit manifests in `registry/`.
- **Thin Colab Launchers (`notebooks/`)**: Notebooks mount Google Drive, sync the latest repository into Colab's ephemeral disk, and invoke `scripts/`.
- **Data Isolation (Google Drive `AssayLoop_Data/`)**: Git tracks only code, configs, scripts, and audit registries. Raw datasets, private ground truth (`private_gt/`), and pre-run tool outputs (`tool_outputs/`) reside exclusively in Google Drive, with agent-visible pools (`processed/`) physically separated from evaluator ground truth (`private_gt/`) from Day 1.

## Repository Layout

```text
AssayLoop/
├── configs/
│   ├── paths.yaml                  # Canonical directory layout & ground-truth isolation map
│   ├── tasks/pilot_tasks.yaml      # Task definitions for T1, T2, T5
│   └── envs/README.md              # Per-tool isolated Colab env strategy
├── registry/
│   ├── data_manifest.yaml          # Raw dataset SHA-256 checksums
│   ├── tool_registry.yaml          # Paper-grade tool audit & runtime registry
│   └── human_verification_log.md   # Tracker for academic checks (H1-H4) & Risks 1-5
├── src/assayloop/
│   ├── config.py                   # YAML config & ASSAYLOOP_DATA_ROOT resolver
│   ├── utils/hashing.py            # SHA-256 file & manifest verification
│   ├── data/                       # Stage 1: ChEMBL RDKit curation & clustering
│   ├── tools/                      # Stage 2: leakage audit, pre-run adapters & cached query API
│   ├── eval/                       # Stage 3: local bias audit & B0-B3 baselines
│   └── sandbox/                    # Stage 4: isolated evaluator harness & snapshot forking
├── scripts/
│   ├── stage_drive_bundle.py       # Local helper to stage raw CSVs for Drive upload
│   ├── verify_setup.py             # End-to-end config, Drive tree & SHA-256 check
│   ├── run_stage1_audit.py         # Stage 1 Part 1: curation, InChIKey & T5 zero audit
│   └── run_stage1_build.py         # Stage 1 Part 2: isolated pools & backend clustering
├── notebooks/
│   └── 00_colab_bootstrap.ipynb    # Thin Stage 0 Colab verification launcher
└── tests/
    ├── test_setup.py               # Automated smoke & isolation tests
    ├── test_curation.py            # Stage 1 Part 1 curation & audit tests
    └── test_stage1_build.py        # Stage 1 Part 2 isolation & clustering tests
```

## Quickstart (Local Verification)

```bash
pip install -e . --no-build-isolation --no-deps
pytest
python scripts/verify_setup.py --data-root local_staging/AssayLoop_Data
```
