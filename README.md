# AST-GL: Adaptive Spatiotemporal Graph Laplacian for Ebola Hotspot Detection

Reproducibility package for the manuscript:
**"Adaptive Spatiotemporal Spectral Clustering for Ebola Outbreak Hotspot Detection:
A Self-Tuning Graph Laplacian Framework Validated on Multi-Country Surveillance Data"**

---

## Datasets (download before running)

### 1. West Africa 2014–2016 (Primary)
```bash
git clone --depth 1 https://github.com/cmrivers/ebola.git data/raw/west_africa_2014
```

### 2. DRC North Kivu 2018–2020 (Cross-validation)
```bash
git clone --depth 1 https://github.com/andersen-lab/ebola-drc-epidemiology.git data/raw/drc_north_kivu
```

---

## Installation

```bash
pip install pandas numpy scipy scikit-learn networkx matplotlib geopandas shapely
```

Python 3.9+ recommended. No GPU required. All scripts run on CPU.

---

## Running the full pipeline

Run scripts in order. Each script reads from `data/processed/` outputs
of previous scripts.

```bash
# Step 1-5: Data pipeline
python 01_consolidate_west_africa.py
python 02_normalize_signals.py
python 03_build_matrix_and_sanity_check.py
python 04_anomaly_detection_correction.py
python 05_build_adjacency_graph.py

# Step 6-7: Baselines
python 06_baseline_static_spectral.py
python 07_baseline_scan_statistic.py      # ~90 seconds

# Step 8: Proposed method
python 08_adaptive_spatiotemporal_laplacian.py

# Step 9-10: Ablation study
python 09_ablation_fixed_coupling.py
python 10_consolidate_ablation_comparison.py

# Step 11-13: Evaluation (11 and 12 are documented flawed designs — kept for audit)
python 11_head_to_head_validation_v1_FLAWED.py
python 12_head_to_head_validation_v2_ARI_NMI.py
python 13_head_to_head_validation_v3_purity.py  # <-- FINAL RESULTS (Table 1)

# Step 14-15: Additional ablations
python 14_phase_sensitivity_ablation.py
python 15_transition_responsiveness_test.py     # <-- FINAL RESULTS (Table 2)

# Step 16: DRC cross-validation
python 16_drc_cross_validation.py               # <-- FINAL RESULTS (Table 4 & 5)
```

**Total runtime:** ~5–8 minutes on a standard laptop.
The scan statistic (Script 07, 999 permutations) is the longest step.

---

## Script index

| Script | Purpose | Key Output |
|--------|---------|-----------|
| 01 | Merge 243 daily CSVs into long-format panel | west_africa_district_panel_long.csv |
| 02 | Normalize variable names to 4 canonical signals | west_africa_canonical_signals.csv |
| 03 | Build cumulative case matrix + sanity check | cum_confirmed_matrix.csv |
| 04 | Two-stage anomaly correction with audit log | cum_confirmed_matrix_clean.csv |
| 05 | Build 49-node administrative adjacency graph | admin_unit_adjacency.json |
| 06 | Baseline 1: Static spectral clustering | baseline1_static_spectral_clusters.csv |
| 07 | Baseline 2: Space-time permutation scan statistic | baseline2_scan_statistic_clusters.json |
| 08 | **Proposed: Adaptive Spatiotemporal Graph Laplacian** | wa_adaptive_clusters.csv |
| 09 | Ablation: fixed-coupling sweep (7 alpha values) | ablation_fixed_coupling_results.csv |
| 10 | Consolidate ablation comparison table + Figure 3 | comparison_adaptive_vs_fixed.csv |
| 11 | Evaluation v1 — threshold-based (FLAWED, kept for audit) | head_to_head_validation_v1_FLAWED.csv |
| 12 | Evaluation v2 — ARI/NMI (also corrected, kept for audit) | head_to_head_validation_v2_ARI_NMI.csv |
| 13 | **Evaluation v3 — cluster purity (FINAL, Table 1)** | head_to_head_validation_v3_purity.csv |
| 14 | Phase sensitivity ablation (early vs. late outbreak) | phase_sensitivity_ablation.csv |
| 15 | **Transition responsiveness test (FINAL, Table 2)** | transition_responsiveness_results.csv |
| 16 | **DRC North Kivu cross-validation (FINAL, Tables 4 & 5)** | drc_adaptive_clusters.csv |
| 17 | Robust West Africa reanalysis using alternative spatial graphs, cleaning variants and multiple random seeds | Revised West Africa evaluation and robustness results |
| 18 | Check and compare administrative adjacency derived from geoBoundaries polygons against the original adjacency graph | revision_adjacency_comparison.csv; admin_unit_adjacency_geoboundaries.json |
| 19 | Revised DRC analysis, including AST-GL and baseline comparisons across multiple random seeds | revision_drc_eval.csv; revision_drc_baselines.json |
| 20 | Generate revised geographical maps and cluster visualisations | Revised study-area and cluster-map figures |
| 21 | Generate the revised AST-GL framework illustration | fig1_framework.png |
| 22 | Generate revised data-related and DRC visualisations | Data-cleaning and DRC figure files |
| 23 | Conduct sensitivity analysis across different numbers of clusters (k = 4–10) | revision_wa_k_sensitivity.csv |
| 24 | Generate revised figures illustrating clustering stability and responsiveness | fig5_stability.png; fig6_responsiveness.png |

---


## Key parameters

All frozen after West Africa design session. NOT re-tuned for DRC:

| Parameter | Value | Set in |
|-----------|-------|--------|
| ALPHA_MAX | 0.3 | Scripts 08, 15, 16 |
| N_EIGENVECTORS | 12 | Scripts 08, 09, 14, 15, 16 |
| K_CLUSTERS | 7 | Scripts 08, 09, 14, 15, 16 |
| Coupling formula | cosine similarity of neighbour affinity vectors | Script 08 |

---

## Outputs directory structure

```
data/
  raw/
    west_africa_2014/       ← cloned from cmrivers/ebola
    drc_north_kivu/         ← cloned from andersen-lab/ebola-drc-epidemiology
  processed/
    *.csv, *.json           ← generated by scripts 01-16
figures/
    *.png                   ← all manuscript figures
notebooks/
    01_*.py ... 16_*.py     ← all 16 analysis scripts
```

---

## Data availability

West Africa data: https://github.com/cmrivers/ebola
DRC North Kivu data: https://github.com/andersen-lab/ebola-drc-epidemiology

Both are open access. The West Africa data compiles WHO and national
Ministry of Health situation reports. The DRC data compiles WHO
situation reports released weekly during the 2018-2020 North Kivu response.

---

## Citation

If you use this code, please cite the manuscript (details to be added
on acceptance) and the two source datasets above.

---

## Revision analyses (response to reviewers, October 2026)

These scripts produce every number, table and figure in the revised manuscript and the Supplementary Material.
Run Scripts 01–08 and 16 first (they write the processed matrices and the DRC matrix), then:

```bash
pip install geopandas matplotlib-scalebar          # extra dependencies for the maps
python notebooks/18_geoboundaries_adjacency_check.py   # polygon adjacency graph + comparison with hand-built graph
python notebooks/17_revision_robust_reanalysis.py      # West Africa: 2 graphs x 3 cleaning variants x 100 k-means seeds (~15 min)
python notebooks/19_revision_drc_reanalysis.py         # DRC: AST-GL + both baselines, 100 seeds (~10 min)
python notebooks/23_revision_k_sensitivity.py          # k = 4..10
python notebooks/20_revision_figures_maps.py           # Figures 2 and 4
python notebooks/21_revision_framework_figure.py       # Figure 1
python notebooks/22_revision_figures_data_drc.py       # Figures 3, 7, 8
python notebooks/24_revision_figures_coupling.py       # Figures 5, 6
```

Key changes relative to the original scripts:

* `astgl_core.py` holds one shared implementation. It uses an exact dense eigensolver
  (`numpy.linalg.eigh`) instead of ARPACK (`eigsh`), whose random start vector made results
  machine-dependent, and reports k-means-dependent results over seeds 0–99.
* The primary West Africa graph is derived from geoBoundaries polygons (shared border >= 5 km),
  `data/processed/admin_unit_adjacency_geoboundaries.json`. The original hand-built graph is kept as a
  sensitivity analysis.
* DRC documented ground truth: six zones named in WHO DON 26 June 2020 (Komanda removed).

Boundary files in `data/geo/` are from geoBoundaries (gbOpen, CC BY 4.0; Runfola et al. 2020, PLoS ONE 15:e0231866),
downloaded from `https://media.githubusercontent.com/media/wmgeolab/geoBoundaries/main/releaseData/gbOpen/<ISO>/<ADM>/`.

Outputs: `results/` (CSV/JSON tables), `figures/revised/` (300-dpi PNG figures).
