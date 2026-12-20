# GUT-TAVI: Butyrate–IL-18 Statistical Analysis

Statistical analysis code for:

> Chong-Nguyen C, Ferro C, Yilmaz B, Tomii D, Dupuy C, Nadal-Desbarats L,
> Nicholson P, Pandey A, Pilgrim T\*, Döring Y\*. **Gut microbiome-derived
> metabolic remodeling and the butyrate–IL-18 inflammatory axis after
> transcatheter aortic valve implantation.** *mSystems*, 2026.

## Overview

`GUT_TAVI_MS1_stats_only.py` reproduces all statistical analyses reported in
the manuscript, including:

- SCFA pre-to-post-TAVI Wilcoxon tests, paired PERMANOVA, and Hotelling T²
- Butyrate × cytokine Spearman correlation matrix (5 × 7, BH-FDR corrected)
- Primary butyrate–IL-18 scatter with 100,000-permutation p-value and
  bootstrap 95% CI
- 3-step sequential mediation (butyrate → IL-18 → IFN-γ)
- Cytokine pre-to-post Wilcoxon + BH-FDR (Table S5)
- All sensitivity analyses: falsification tests, E-value, Hb-adjusted partial
  Spearman, medication adjustment, demographic adjustment, calcium-score
  adjustment, baseline covariate adjustment (Table S8), storage-time bias
  assessment, baseline sampling timing sensitivity
- Isovalerate ROC with LOO optimism correction
- SCFA responder vs adverse-event analysis (Fisher exact, OR, 1-year follow-up)
- Microbiome guild trajectory Wilcoxon + cross-omics SCFA-producer correlation
- Delta-metabolite vs delta-haemodynamics correlation matrix

Figure generation is in a separate script (`GUT_TAVI_MS1_analysis.py`), not
included here.

## Requirements

Python >= 3.9 with:

```
numpy
pandas
openpyxl
scikit-learn
scipy
```

Install with:

```bash
pip install numpy pandas openpyxl scikit-learn scipy
```

## Setup

Open `GUT_TAVI_MS1_stats_only.py` and update **line 38** to point to the root
of the GUT-TAVI dataset on your system:

```python
BASE = "/path/to/GUT TAVI-CAS merged"   # <-- update this
```

## Data availability

| Data type | Location |
|---|---|
| SCFA, TMAO, and tryptophan metabolomics (raw, pre/post) | MetaboLights **MTBLS16976** |
| Cytokine panel (MSD 8-plex: IL-18, IL-1β, TNF-α, IFN-γ, IL-17A, IL-17B, IL-5) | **This repository** — `cytokines_MSD_8plex.csv` |
| Clinical data, adjudicated adverse events, echocardiography | Available from the corresponding author on reasonable request |

**No patient names or dates of birth are included in any file in this repository.**

`cytokines_MSD_8plex.csv` contains PRE and POST serum cytokine concentrations
(pg/mL) for all 40 patients. The `sample_id` column uses the format
`"6738006 PRE"` — identical to the sample identifiers in the MetaboLights
SCFA assay file — so the two datasets can be joined directly on that field.

The metabolomics files from MetaboLights can be used with this script after
placing them under `BASE` and updating `BASE` to match the directory structure
described in the script header.

Sections requiring clinical data (Sections 6g–6j, 8c) will print an
informative skip message if the corresponding files are not found.

## Running

```bash
python GUT_TAVI_MS1_stats_only.py
```

All results are written to a `results/` subdirectory created automatically
next to the script. Key output files:

| File | Contents |
|---|---|
| `Sec3b_cytokine_prepost_wilcoxon.csv` | Per-cytokine Wilcoxon + FDR (Table S5) |
| `A1_A5_permutation_100k_results.csv` | Full 5×7 SCFA×cytokine matrix, 100k-permutation p |
| `A4_ROC_optimism_results.csv` | Isovalerate ROC, LOO, bootstrap optimism |
| `A6_PERMANOVA_paired_results.csv` | Paired vs unpaired PERMANOVA comparison |
| `MC3_storage_time_results.csv` | Storage-time bias assessment |
| `Sec6i_baseline_adjustment_results.csv` | Baseline butyrate/IL-18 adjustment (Table S8) |

## Correspondence

Caroline Chong-Nguyen  
Department of Angiology, Inselspital, Bern University Hospital,
University of Bern, Switzerland  
Department of Cardiology, Biel/Bienne Hospital, Switzerland
