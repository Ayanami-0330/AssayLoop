# AssayLoop Risk & Academic Verification Log

This registry tracks the **5 pre-run risks (R1-R5)** and **4 academic-access literature verifications (H1-H4)** defined in `two_week_technical_framework.md`. Entries are updated at every milestone.

---

## 1. Academic-Access Verification Log (H1-H4)

| ID | Verification Target | Stage | Status | Record & Conclusion |
|---|---|---|---|---|
| **H1** | Sanofi MMP-8 and FXa primary papers (2002-2012): assay protocol, full Sanofi PDB exclusion list, and whether T1 `pIC50 = 4.0` corresponds to the `IC50 = 100 uM` detection floor | Stage 1-2 | `[Stage 2 Pending PDB List]` | `RetroDMTA (Mas et al., Digital Discovery 2026, Table 1)` sets MMP-8 `pIC50` and FXa `pKi` LTV at `8.5`; Refs [26-30] cite the 5 primary Sanofi FXa papers for Stage 2 PDB exclusion. Stage 1 quantified lower-limit pileup: T1 has `114/430 (26.5%)` near `pIC50 = 4.0` (113 exact, 1 float offset; `110/114` in `Pyrimidine_bisamide`, which has `0/114` hits); T2 has `5/1,015 (0.5%)` at `pKi = 4.0`. Stage 1 also flagged two downstream structural constraints on T1: `Aminoacid` dominates (`266/430`, `38/49` hits) leaving only 2 official series with `hits >= 5`, and `13/30` ambiguous-14 stereo groups carry conflicting hit labels. |
| **H2** | OpenADMET-ExpansionRx primary report and Zenodo metadata on HLM CLint units and the 15 literal `0.0` test values | Stage 1 | `[Policy Locked]` | `OpenADMET-ExpansionRx (Castellanos et al., ChemRxiv 2026, Table 1/2 & Appendix 1)` confirms unit `mL/min/kg` and 280 (`5.8%`) censored HLM rows. Stage 1 restored all 228 omitted late-test censored rows (`213` `< 4.5` + `15` `> 252.5`) into `test_full_1010`; all 15 test and 164 train `0.0` entries are literal numeric `"0"` pre-`E-0021088`. Project lead approved retaining the 15 literal `"0"` records as valid low-clearance hits while flagging them in `private_gt` for sensitivity analysis. |
| **H3** | Biogen 2023 primary paper and SI explanation of efflux ratios `< 1` | Stage 4 (Phase 2 T6 prep) | `[Pending]` | Determines whether Phase 2 T6 retains efflux ratio or switches to aqueous solubility from the same table. |
| **H4** | Primary citations and training-data cutoffs of final shortlisted Stage 2 open-source tools | End of Stage 2 | `[Pending Shortlist]` | Local papers already cover `PoseBusters`, `SMARTCyp`, and `MetalProGNet`; complete after Stage 2 admission tests finalize the shortlist. |

---

## 2. Pre-Run Engineering & Scientific Risks (R1-R5)

| ID | Risk Summary | Target Stage | Status | Mitigation & Current Evidence |
|---|---|---|---|---|
| **R1** | Two-layer memorization of legacy Sanofi ligands and protein pockets in T1/T2 | Stage 2 | `[Open]` | Audit 27-char and 14-char standardized InChIKey overlap against original training snapshots, exclude all Sanofi PDB IDs when selecting independent high-resolution holo crystals, strip PDB/target identifiers from receptor headers, and log 3D pocket template similarity. |
| **R2** | Zn-protein docking failures or mis-scoring in T1; weak public zero-shot ADMET models in T5 | Stage 2-3 | `[Open]` | Evaluate `AutoDock4Zn` alongside `MetalProGNet` under identical deterministic stability gates; `Castellanos et al. (ChemRxiv 2026, Section 4.4)` confirms negative zero-shot R^2 on HLM CLint, so `SMARTCyp` stays strictly a metabolic soft-spot diagnostic report and a historical model trained exclusively on private `dev_train_3759.csv` (`765/3,759 = 20.4%` exact `<= 4.5`) remains ready as fallback. Stage 3 uses paired-difference bootstrap (`Section 3.4`). |
| **R3** | T5 hit-threshold definition, censoring regime shift, and 15 literal `"0"` records | Stage 1 & Stage 3 | `[Stage 1 Locked; Stage 3 Sensitivity Pending]` | `test_full_1010` and primary cutoff `HLM CLint <= 4.5 mL/min/kg` (`254/1,010 = 25.1%`) are locked as an **assay-LLOQ design choice** eliminating the 5.22x `E-0021088` reporting cliff with 100% decidable hit labels. Because `213/254 (83.9%)` hits are left-censored `< 4.5` (`41/782 = 5.2%` exact hits), Stage 3 reports: (1) early-training reporting LLOQ `<= 8.6 mL/min/kg` (`374/1,010 = 37.0%`, 47 raw `< 8.6` rows in early train and 0 in late test; `Castellanos et al., ChemRxiv 2026, Section 3.1 p. 10`); (2) runtime-computed full-pool quantiles strictly above the `25.1%` censoring floor (`0.40 = 10.2`, `0.50 = 15.65 mL/min/kg` at exact precision; `0.10/0.15` full-pool quantiles are mathematically undecidable below `< 4.5`); (3) threshold-free continuous ranking (`Spearman rho` / `Kendall tau` on the 782 exact values plus censored-aware concordance on full 1,010); and (4) empirical medicinal-chemistry reference `<= 18.9 mL/min/kg` (`561/1,010 = 55.5%`, `Handa & Bender, Drug Discov. Today 2025, Table 1, p. 7`, citing `Fagerholm 2022` bioRxiv `< 20-25 uL/min/mg` x `Tess et al., AAPS J. 2023, Table I` `0.945`, non-regulatory reference only due to its 55.5% hit rate), alongside the 15-zero sensitivity check. |
| **R4** | Phase 2 T6 (Biogen efflux ratio) noise trap near low ratios | Stage 4 (deferred) | `[Deferred; Outside Pilot]` | Resolve via H3 literature check before Phase 2 expansion. |
| **R5** | Whether agents also rank remaining untested candidates after Round 5 (MD vs. PPT discrepancy) | Before Stage 4 | `[Decision Pending]` | Marked `post_round5_rerank: TBD` in `configs/tasks/pilot_tasks.yaml`; freeze before sandbox API implementation. |

---

## 3. Stage 1 Clustering Methodological Note

- **T5 UPGMA cutoff plateau and sensitivity**: Across the coarse-series ECFP4 distance grid (`d=0.55-0.75`, mean intra-cluster Tanimoto `0.25-0.45`), T5 exhibits a shallow Silhouette plateau across `d=0.55-0.65` (`0.198 / 0.207 / 0.195`). `agg_avg_d60` serves as the locked Stage 1 representative (9 clusters satisfying `size>=15 & hits>=5`, `80.2%` coverage, zero zero-hit large clusters), while Stage 3 reports clustering sensitivity across `d=0.55`, `d=0.65`, and `d=0.70`.
- **T1/T2 external series alignment**: Curated medicinal-chemistry `SERIES_ID` partitions remain the direct primary grouping for T1 and T2. Unsupervised UPGMA Silhouette only partially recovers human series boundaries (for example, T1 `agg_avg_d70` reaches ARI `0.794` whereas Silhouette peaks at `agg_avg_d60` with ARI `0.375`).
