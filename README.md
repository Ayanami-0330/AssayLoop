# AssayLoop

**Can wet-lab feedback improve an AI agent's molecular screening decisions under a tight 40-compound budget?**

AssayLoop is a controlled replay benchmark for evaluating iterative, wet-lab-feedback-driven screening in drug discovery. The pilot benchmark covers three distinct tasks:

- **T1 (`t1_mmp8`)**: RetroDMTA · MMP-8 (`pIC50` maximize, 430 compounds, catalytic Zn2+/Ca2+ metalloprotease)
- **T2 (`t2_fxa`)**: RetroDMTA · FXa (`pKi` maximize, 1,015 compounds, 15 chemical series with sparse high-yield pockets)
- **T5 (`t5_openadmet_hlm`)**: OpenADMET-ExpansionRx · HLM CLint (`mL/min/kg` minimize, 1,010 test compounds consisting of 782 exact and 228 restored censored measurements, plus 3,759 early exact development compounds)

## Architecture: Code in GitHub, Data in Google Drive, Compute in Colab

- **Code & Configuration (GitHub)**: Reusable modules live in `src/assayloop/`, declarative task and tool settings in `configs/`, CLI entrypoints in `scripts/`, and audit manifests in `registry/`.
- **Thin Colab Launchers (`notebooks/`)**: Notebooks mount Google Drive, sync the repository onto Colab's ephemeral disk, and invoke `scripts/`.
- **Three-Tier Data Isolation (`AssayLoop_Data/`)**: Git tracks only code, configuration, tests, and audit registries. All datasets, structures, weights, cached tool outputs, and reports reside outside Git under three strictly separated visibility tiers enforced by `configs/paths.yaml` and `src/assayloop/config.py`:
  - **`agent_visible`**: `processed/` — anonymized candidate pools exposed directly to the screening agent.
  - **`api_served_cache`**: `tool_outputs/` — sanitized evaluator-hosted pre-run cache served strictly per `cand_id` through the tool interface; never mounted directly inside the agent sandbox.
  - **`evaluator_only`**: `raw/`, `private_gt/`, `receptors/`, `tool_outputs_smoke/`, `runs/`, `reports/` — raw source files, private ground truth, crystal preparation artifacts, smoke-test bundles, execution logs, and audit reports.

## Repository Layout

```text
AssayLoop/
├── configs/
│   ├── paths.yaml                  # Canonical directory layout and three-tier isolation map
│   ├── tasks/
│   │   └── pilot_tasks.yaml        # Pilot task definitions, thresholds, and clustering rules
│   ├── tools/
│   │   └── pilot_tools.yaml        # Candidate tools, receptor sets, gates, and compute budget
│   └── envs/
│       ├── README.md               # Isolated Colab environment strategy
│       └── tools/*.yaml            # Per-tool Colab installation and weight-artifact recipes
├── registry/
│   ├── data_manifest.yaml          # Raw dataset byte sizes and SHA-256 checksums
│   ├── tool_registry.yaml          # Tool audit, cutoff, and runtime registry
│   └── human_verification_log.md   # Primary-literature and pre-run risk verification log
├── src/assayloop/
│   ├── config.py                   # YAML loaders, path isolation checks, and tool config validation
│   ├── utils/
│   │   ├── common.py               # Shared formatting and utility helpers
│   │   └── hashing.py              # SHA-256 file and manifest verification
│   ├── data/                       # Chemistry curation, anonymization, isolation, and clustering
│   ├── tools/
│   │   ├── schema.py               # Label-free pool loader and tool-output bundle contract
│   │   ├── stereo.py               # Deterministic 3D stereoisomer enumeration and truncation census
│   │   ├── receptors.py            # Holo receptor quality audit, protonation, and docking box sizing
│   │   ├── leakage.py              # Target-isolated training-data overlap and template audits
│   │   ├── gates.py                # Signed Spearman pruning, admission gates, and budget checks
│   │   ├── sanitizer.py            # Header stripping, PDB whitelist cleaning, and bundle leak scans
│   │   ├── reporting.py            # Dynamic Markdown and JSON audit report rendering
│   │   └── adapters/               # Docking, co-folding, ADMET, diagnostic, and historical adapters
│   ├── eval/                       # Evaluation metrics and baseline harnesses (planned)
│   └── sandbox/                    # Isolated feedback sandbox and snapshot management (planned)
├── scripts/
│   ├── stage_drive_bundle.py       # Local helper to stage raw CSVs for Drive upload
│   ├── verify_setup.py             # End-to-end config, directory tree, and SHA-256 verification
│   ├── check_repo_hygiene.py       # Repository style, language, and blocked-artifact gate
│   ├── run_stage1_audit.py         # Chemistry curation, InChIKey conservation, and censoring audit
│   ├── run_stage1_build.py         # Isolated candidate pool generation and structural clustering
│   └── run_stage2_audit.py         # Tool leakage, receptor, stereo, smoke-test, and budget audit CLI
├── notebooks/
│   └── 00_colab_bootstrap.ipynb    # Thin Colab verification and environment bootstrap launcher
└── tests/
    ├── test_setup.py               # Config, three-tier isolation, manifest, and hygiene tests
    ├── test_curation.py            # Chemistry curation, censoring, and audit tests
    ├── test_stage1_build.py        # Anonymization, isolation, and clustering tests
    └── test_tools.py               # Tool schema, sanitizer, gates, receptor, adapter, and CLI tests
```

## Quickstart (Local Verification)

```bash
pip install -e . --no-build-isolation --no-deps
python -m pytest -v
python scripts/check_repo_hygiene.py
python scripts/verify_setup.py --data-root local_staging/AssayLoop_Data
```
