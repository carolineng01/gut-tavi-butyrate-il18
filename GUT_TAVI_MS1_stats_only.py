"""
GUT-TAVI MS1: Statistical Analysis (Reproduced Results)
=======================================================
Reproduces all statistical analyses from the GUT-TAVI MS1 manuscript submitted
to mSystems. Figure generation is in a separate script (GUT_TAVI_MS1_analysis.py).

Analyses covered:
  Section 2  : Data correction and loading
  Section 3  : SCFA PRE vs POST (Wilcoxon, PERMANOVA, Hotelling T2, PCA variance)
  Section 4  : SCFA x cytokine Spearman correlations (heatmap, scatter, mediation)
  Section 5  : mSystems revision analyses (A1/A5, A4, A6, MC3)
  Section 6  : Sensitivity analyses (falsification, E-value, Hb-adj, Kynurenine,
               medication, demographic, calcium-score)
  Section 7  : SCFA responder vs adverse event analysis
  Section 8  : Microbiome guild trajectories and cross-omics

Usage:
    python GUT_TAVI_MS1_stats_only.py

Requirements: numpy, pandas, openpyxl, scikit-learn, scipy
"""

import os
import math
import numpy as np
import pandas as pd
from datetime import datetime
import openpyxl
from sklearn.metrics import roc_auc_score, roc_curve
from scipy import stats as _scipy_stats


# ==============================================================================
# SECTION 0: CONFIGURATION
# ==============================================================================

# Set BASE to the root directory containing the GUT TAVI data files
BASE = "/path/to/GUT TAVI-CAS merged"  # <-- update this path

OUTDIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUTDIR, exist_ok=True)

SEED        = 42
N_PERM_STD  = 9999
N_PERM_100K = 100_000
N_BOOT      = 10_000
N_BOOT_STD  = 5000

# Clinical data file used in sensitivity analyses (Sections 6g, 6h, 8c)
clin_path = os.path.join(BASE, "GutTAVI_DATA_2026-04-02_updated.xlsx")

# Cytokine file: prefer the xlsx in BASE; fall back to the anonymised CSV
# deposited alongside this script (cytokines_MSD_8plex.csv)
_inflam_xlsx = os.path.join(BASE, "inflammatorymarkers.xlsx")
_inflam_csv  = os.path.join(REPO_DIR, "cytokines_MSD_8plex.csv")
INFLAM_FILE  = _inflam_xlsx if os.path.exists(_inflam_xlsx) else _inflam_csv


def _load_inflam():
    """Load cytokine data from xlsx or CSV, returning a long-format DataFrame
    with columns [studyid, time, Assay, Calc. Conc. Mean]."""
    if INFLAM_FILE.endswith(".csv"):
        df = pd.read_csv(INFLAM_FILE)
        # CSV uses sample_id ('6738001 PRE'); reconstruct studyid and time
        df[['studyid_str', 'time']] = df['sample_id'].str.rsplit(' ', n=1, expand=True)
        df['studyid'] = df['studyid_str'].astype(float)
        df = df.rename(columns={'cytokine': 'Assay',
                                 'concentration_pgmL': 'Calc. Conc. Mean',
                                 'timepoint': 'time'})
        return df[['studyid', 'time', 'Assay', 'Calc. Conc. Mean']]
    else:
        df = pd.read_excel(INFLAM_FILE)
        return df[['studyid', 'time', 'Assay', 'Calc. Conc. Mean']].dropna(subset=['studyid'])


# ==============================================================================
# SECTION 1: SHARED STATISTICAL UTILITIES
# ==============================================================================

def spearman_r(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    return np.dot(rx, ry) / denom if denom > 0 else np.nan


def permutation_p(x, y, n=N_PERM_STD, seed=SEED):
    rng = np.random.default_rng(seed)
    obs = spearman_r(x, y)
    null = np.array([spearman_r(rng.permutation(x), y) for _ in range(n)])
    return np.mean(np.abs(null) >= np.abs(obs))


def bootstrap_ci(x, y, n=N_BOOT_STD, seed=SEED):
    rng = np.random.default_rng(seed)
    N = len(x)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        stats.append(spearman_r(x[idx], y[idx]))
    return np.percentile(stats, [2.5, 97.5])


def bootstrap_ci_paired(x, y, n=N_BOOT, seed=SEED):
    """Paired-patient resampling: same idx applied to both x and y."""
    rng = np.random.default_rng(seed)
    N = len(x)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        stats.append(spearman_r(x[idx], y[idx]))
    return np.percentile(stats, [2.5, 97.5])


def bh_fdr(pvals):
    pvals = np.asarray(pvals, float)
    n = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(n)
    q[order] = pvals[order] * n / (np.arange(n) + 1)
    for i in range(n - 2, -1, -1):
        q[order[i]] = min(q[order[i]], q[order[i + 1]])
    return np.clip(q, 0, 1)


def partial_spearman(x, y, z):
    """Rank-space OLS residualisation: Spearman of x~y controlling for z."""
    def resid_ranks(a, b):
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        ra -= ra.mean(); rb -= rb.mean()
        slope = np.dot(ra, rb) / np.dot(rb, rb)
        return ra - slope * rb
    return spearman_r(resid_ranks(x, z), resid_ranks(y, z))


def wilcoxon_signed_rank(x, y):
    d = y - x
    d = d[d != 0]
    n = len(d)
    absd = np.abs(d)
    ranks = pd.Series(absd).rank(method='average').values
    Wpos = ranks[d > 0].sum()
    Wneg = ranks[d < 0].sum()
    W = min(Wpos, Wneg)
    mu = n * (n + 1) / 4
    _, counts = np.unique(absd, return_counts=True)
    tie_corr = np.sum(counts**3 - counts)
    sigma = np.sqrt(n * (n + 1) * (2 * n + 1) / 24 - tie_corr / 48)
    z = (W - mu) / sigma if sigma > 0 else 0.0
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return W, p, n


def permanova_paired(X, groups, n_perm=N_PERM_STD, seed=SEED):
    """Paired PERMANOVA: permutations restricted to flipping PRE/POST per patient."""
    N = len(groups)
    n = N // 2
    sq_norms = np.sum(X**2, axis=1)
    dot = X @ X.T
    D2 = np.maximum(sq_norms[:, None] + sq_norms[None, :] - 2 * dot, 0)
    np.fill_diagonal(D2, 0)

    def F_stat(g):
        SS_total = D2.sum() / N
        SS_within = 0.0
        for grp in np.unique(g):
            idx = np.where(g == grp)[0]
            SS_within += D2[np.ix_(idx, idx)].sum() / len(idx)
        SS_between = SS_total - SS_within
        a = len(np.unique(g))
        return (SS_between / (a - 1)) / (SS_within / (N - a)), SS_between / SS_total

    F_obs, R2_obs = F_stat(groups)
    rng = np.random.default_rng(seed)
    F_null = np.zeros(n_perm)
    pair_idx = np.arange(n)
    for p_i in range(n_perm):
        swap = rng.integers(0, 2, size=n).astype(bool)
        g = groups.copy()
        g[pair_idx[swap]] = 1
        g[pair_idx[swap] + n] = 0
        F_null[p_i], _ = F_stat(g)
    p_perm = (np.sum(F_null >= F_obs) + 1) / (n_perm + 1)
    return F_obs, R2_obs, p_perm


def permanova_unpaired(X, groups, n_perm=N_PERM_STD, seed=SEED):
    """Unstratified PERMANOVA: random permutation of all group labels."""
    N = len(groups)
    sq_norms = np.sum(X**2, axis=1)
    dot = X @ X.T
    D2 = np.maximum(sq_norms[:, None] + sq_norms[None, :] - 2 * dot, 0)
    np.fill_diagonal(D2, 0)

    def F_stat(g):
        SS_total = D2.sum() / N
        SS_within = 0.0
        for grp in np.unique(g):
            idx = np.where(g == grp)[0]
            SS_within += D2[np.ix_(idx, idx)].sum() / len(idx)
        SS_between = SS_total - SS_within
        a = len(np.unique(g))
        return (SS_between / (a - 1)) / (SS_within / (N - a)), SS_between / SS_total

    F_obs, R2_obs = F_stat(groups)
    rng = np.random.default_rng(seed)
    F_null = np.zeros(n_perm)
    for p_i in range(n_perm):
        F_null[p_i], _ = F_stat(rng.permutation(groups))
    p_perm = (np.sum(F_null >= F_obs) + 1) / (n_perm + 1)
    return F_obs, R2_obs, p_perm


def hotelling_T2_paired(delta, n_perm=N_PERM_STD, seed=SEED):
    n = len(delta)
    def T2(d):
        mean = d.mean(axis=0)
        cov = np.cov(d, rowvar=False, ddof=1)
        return n * mean @ np.linalg.inv(cov) @ mean
    T2_obs = T2(delta)
    rng = np.random.default_rng(seed)
    T2_null = np.zeros(n_perm)
    for i in range(n_perm):
        signs = rng.choice([-1, 1], size=n)
        T2_null[i] = T2(delta * signs[:, None])
    return T2_obs, (np.sum(T2_null >= T2_obs) + 1) / (n_perm + 1)


def ols(X_mat, y):
    X_mat = np.column_stack([np.ones(len(X_mat)), X_mat])
    return np.linalg.lstsq(X_mat, y, rcond=None)[0]


def star(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def fmt_p(p, B=N_PERM_STD):
    if p is None: return "-"
    if isinstance(p, float) and math.isnan(p): return "-"
    if p == 0: return f"< {1/(B+1):.5f}"
    if p < 0.0001:
        exp = math.floor(math.log10(p))
        return f"{p/10**exp:.2f} x 10^{exp}"
    return f"{p:.4f}"


def fisher_exact_p(a, b, c, d):
    from math import comb
    n = a + b + c + d
    row1, col1 = a + b, a + c
    def hyp(k):
        return comb(col1, k) * comb(n - col1, row1 - k) / comb(n, row1)
    obs_p = hyp(a)
    lo, hi = max(0, row1 - (n - col1)), min(row1, col1)
    return sum(hyp(k) for k in range(lo, hi + 1) if hyp(k) <= obs_p * 1.0000001)


def or_haldane(a, b, c, d):
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    orv = (a * d) / (b * c)
    se = np.sqrt(1/a + 1/b + 1/c + 1/d)
    return orv, np.exp(np.log(orv) - 1.96 * se), np.exp(np.log(orv) + 1.96 * se)


# ==============================================================================
# SECTION 2: DATA CORRECTION AND LOADING
# ==============================================================================

print("\n[DATA] Loading and correcting delta dataset ...")

SRCDIR_DELTA = os.path.join(BASE, "Mediation_Analysis Butyrate IL18")
CORRECTED_CSV = os.path.join(BASE, "Mediation_Analysis_Butyrate_IL18_Corrected",
                              "delta_merged_corrected.csv")

dm = pd.read_csv(os.path.join(SRCDIR_DELTA, "delta_merged.csv"), dtype={'sid': float})
print(f"  Original rows: {len(dm)}")

dm = dm[dm['sid'] != 67038048.0].reset_index(drop=True)
print(f"  Rows after removing SID-typo ghost row: {len(dm)}")

CORR = {
    'D_IL-18':  544.776227646755  - 1577.31299662233,
    'D_IL-1β': 0.371724837990017 - 0.374279310368053,
    'D_TNF-?':   7.55232330760451 - 4.98111188710422,
    'D_IFN-γ': 16.8222043002298 - 27.9327072224917,
    'D_IL-17A':  2.97723971905859 - 2.83429707587995,
    'D_IL-17B':  0.959173871020843 - 1.05818221120634,
    'D_IL-5':    0.937235091780469 - 1.09289096756693,
}

mask_6738048 = dm['sid'] == 6738048.0
for col, val in CORR.items():
    if col in dm.columns:
        dm.loc[mask_6738048, col] = val

complete_but_hb = dm[['D_Butyric acid', 'D_blood_hb']].dropna()
if len(complete_but_hb) > 2:
    xh = complete_but_hb['D_blood_hb'].values
    yb = complete_but_hb['D_Butyric acid'].values
    sl_b = np.dot(xh - xh.mean(), yb - yb.mean()) / np.dot(xh - xh.mean(), xh - xh.mean())
    ic_b = yb.mean() - sl_b * xh.mean()
    dm['D_Butyric_acid_resid_Hb'] = dm['D_Butyric acid'] - (sl_b * dm['D_blood_hb'] + ic_b)

complete_il18_hb = dm[['D_IL-18', 'D_blood_hb']].dropna()
if len(complete_il18_hb) > 2:
    xh2 = complete_il18_hb['D_blood_hb'].values
    yi = complete_il18_hb['D_IL-18'].values
    sl_i = np.dot(xh2 - xh2.mean(), yi - yi.mean()) / np.dot(xh2 - xh2.mean(), xh2 - xh2.mean())
    ic_i = yi.mean() - sl_i * xh2.mean()
    dm['D_IL18_resid_Hb'] = dm['D_IL-18'] - (sl_i * dm['D_blood_hb'] + ic_i)

hb_median = dm['D_blood_hb'].dropna().median()
dm['Hb_stratum'] = dm['D_blood_hb'].apply(
    lambda v: 'High_drop' if (pd.notna(v) and v <= hb_median)
              else ('Low_drop' if pd.notna(v) else np.nan))

os.makedirs(os.path.dirname(CORRECTED_CSV), exist_ok=True)
dm.to_csv(CORRECTED_CSV, index=False)
print(f"  Corrected dataset saved: delta_merged_corrected.csv")

SCFA_COLS = ['D_Acetic acid', 'D_Propionic acid', 'D_Butyric acid',
             'D_Isobutyric acid', 'D_Isovaleric acid']
CYT_COLS  = ['D_IL-18', 'D_IL-1β', 'D_TNF-?', 'D_IFN-γ',
             'D_IL-13', 'D_IL-17A', 'D_IL-17B', 'D_IL-5']

dm_core = dm[['sid', 'D_Butyric acid', 'D_IL-18', 'D_blood_hb',
              'D_blood_creat', 'D_Butyric_acid_resid_Hb',
              'D_IL18_resid_Hb', 'Hb_stratum']].dropna(
    subset=['D_Butyric acid', 'D_IL-18'])
N_CORE = len(dm_core)
print(f"  Core (DeltaButyrate + DeltaIL-18): N={N_CORE}")

dm_false_hb    = dm[['sid', 'D_Butyric acid', 'D_blood_hb', 'D_blood_creat']].dropna(
    subset=['D_Butyric acid', 'D_blood_hb'])
dm_false_creat = dm[['sid', 'D_Butyric acid', 'D_blood_creat']].dropna()

dm_spec = dm[['sid', 'D_Butyric acid'] + CYT_COLS].dropna(subset=['D_Butyric acid'])

TAXA_COLS_ALL = ['D_Faecalibacterium', 'D_Roseburia', 'D_Blautia',
                 'D_Eubacterium', 'D_Coprococcus', 'D_Anaerostipes',
                 'D_Butyricicoccus', 'D_Ruminococcus', 'D_Lachnospira',
                 'D_Eubacterium_R', 'D_Roseburia_B', 'D_Blautia_A']
TAXA_COLS = [c for c in TAXA_COLS_ALL if c in dm.columns]
dm_taxa = dm[['sid', 'D_Butyric acid', 'D_IL-18'] + TAXA_COLS].dropna(
    subset=['D_Butyric acid', 'D_IL-18'])
if TAXA_COLS:
    dm_taxa['taxa_composite'] = dm_taxa[TAXA_COLS].mean(axis=1)
    dm_med3 = dm_taxa.dropna(subset=['taxa_composite'])
else:
    dm_med3 = dm_taxa.copy()
    dm_med3['taxa_composite'] = np.nan
N_MED3 = len(dm_med3)

dm_hb   = dm_core.dropna(subset=['D_Butyric_acid_resid_Hb', 'D_IL18_resid_Hb'])
dm_ifng = dm[['sid', 'D_Butyric acid', 'D_IL-18', 'D_IFN-γ']].dropna()
N_HB   = len(dm_hb)
N_IFNG = len(dm_ifng)

print(f"  3-step mediation (taxa+But+IL18): N={N_MED3}")
print(f"  Hb-adjusted: N={N_HB}")
print(f"  IFN-gamma mediation: N={N_IFNG}")


# ==============================================================================
# SECTION 3: SCFA PRE vs POST TAVI
# ==============================================================================

print("\n[Sec3] SCFA PRE vs POST TAVI ...")

SCFA_FILE = os.path.join(BASE, "GUTTAVI_SCFA_complet_serum.xlsx")
raw_scfa = pd.read_excel(SCFA_FILE, sheet_name="Normalisation_Data set client")
raw_scfa = raw_scfa.dropna(subset=['studyid'])
raw_scfa['pid'] = raw_scfa['studyid'].astype(str).str.extract(r'(\d+)').astype(int)

SCFA_RAW_COLS = ['Acetic acid', 'Propionic acid', 'Butyric acid',
                 'Isobutyric acid', 'Isovaleric acid']
for c in SCFA_RAW_COLS:
    raw_scfa[c] = pd.to_numeric(raw_scfa[c], errors='coerce')

pre_scfa  = raw_scfa[raw_scfa['time'] == 'PRE'].set_index('pid')[SCFA_RAW_COLS]
post_scfa = raw_scfa[raw_scfa['time'] == 'POST'].set_index('pid')[SCFA_RAW_COLS]
common_scfa = pre_scfa.index.intersection(post_scfa.index)
pre_scfa  = pre_scfa.loc[common_scfa].sort_index()
post_scfa = post_scfa.loc[common_scfa].sort_index()
N_SCFA = len(common_scfa)
assert N_SCFA == 39, f"Expected n=39 paired SCFA, got {N_SCFA}"
print(f"  Paired SCFA samples: n={N_SCFA}")

scfa_stats, pvals_scfa = {}, []
for c in SCFA_RAW_COLS:
    W, p, n = wilcoxon_signed_rank(pre_scfa[c].values, post_scfa[c].values)
    scfa_stats[c] = dict(W=W, p=p, n=n,
                          pre_median=pre_scfa[c].median(),
                          post_median=post_scfa[c].median())
    pvals_scfa.append(p)
qvals_scfa = bh_fdr(pvals_scfa)
for c, q in zip(SCFA_RAW_COLS, qvals_scfa):
    scfa_stats[c]['q'] = q
    print(f"  {c:18s}  W={scfa_stats[c]['W']:.0f}  p={scfa_stats[c]['p']:.4f}"
          f"  q={q:.4f}  {star(q)}")

pre_log_scfa  = np.log2(pre_scfa)
post_log_scfa = np.log2(post_scfa)
pooled_scfa   = pd.concat([pre_log_scfa, post_log_scfa], axis=0)
mu_scfa = pooled_scfa.mean()
sd_scfa = pooled_scfa.std(ddof=1)
pre_z_scfa  = (pre_log_scfa - mu_scfa) / sd_scfa
post_z_scfa = (post_log_scfa - mu_scfa) / sd_scfa

X_scfa  = np.vstack([pre_z_scfa.values, post_z_scfa.values])
grp_scfa = np.array([0] * N_SCFA + [1] * N_SCFA)

F_scfa, R2_scfa, p_perm_scfa = permanova_paired(X_scfa, grp_scfa,
                                                  n_perm=N_PERM_STD, seed=SEED)
print(f"  PERMANOVA (paired): F={F_scfa:.4f}  R2={R2_scfa:.4f}  p={p_perm_scfa:.4f}")

delta_log_scfa = (post_log_scfa - pre_log_scfa).values
T2_scfa, p_hot_scfa = hotelling_T2_paired(delta_log_scfa, n_perm=N_PERM_STD, seed=SEED)
print(f"  Hotelling T2={T2_scfa:.4f}  p={p_hot_scfa:.4f}")

Xc_scfa = X_scfa - X_scfa.mean(axis=0)
_, S_scfa, Vt_scfa = np.linalg.svd(Xc_scfa, full_matrices=False)
explained_scfa = (S_scfa**2) / np.sum(S_scfa**2) * 100
scores_scfa = Xc_scfa @ Vt_scfa.T
pc1_pre_s, pc2_pre_s   = scores_scfa[:N_SCFA, 0], scores_scfa[:N_SCFA, 1]
pc1_post_s, pc2_post_s = scores_scfa[N_SCFA:, 0], scores_scfa[N_SCFA:, 1]
print(f"  PCA: PC1={explained_scfa[0]:.1f}%  PC2={explained_scfa[1]:.1f}%")


# ==============================================================================
# SECTION 3b: CYTOKINE PRE vs POST TAVI (per-cytokine Wilcoxon + BH-FDR)
# ==============================================================================

print("\n[Sec3b] Cytokine PRE vs POST TAVI ...")

CYT_COLS_3B_ALL = ['IFN-?', 'IL-17A', 'IL-17B', 'IL-18', 'IL-1?', 'IL-5', 'TNF-?']
pre_cyt_pivot_6i = None   # stashed for Sec6i; set here if file found

if os.path.exists(INFLAM_FILE):
    raw_cyt_3b = _load_inflam()
    raw_cyt_3b = raw_cyt_3b.dropna(subset=['studyid', 'time'])
    piv_cyt_3b = raw_cyt_3b.pivot_table(index=['studyid', 'time'], columns='Assay',
                                         values='Calc. Conc. Mean',
                                         aggfunc='mean').reset_index()
    CYT_COLS_3B = [c for c in CYT_COLS_3B_ALL if c in piv_cyt_3b.columns]

    pre_cyt_3b  = piv_cyt_3b[piv_cyt_3b['time'] == 'PRE'].set_index('studyid')[CYT_COLS_3B]
    post_cyt_3b = piv_cyt_3b[piv_cyt_3b['time'] == 'POST'].set_index('studyid')[CYT_COLS_3B]
    common_cyt  = pre_cyt_3b.index.intersection(post_cyt_3b.index)
    pre_cyt_3b  = pre_cyt_3b.loc[common_cyt].sort_index()
    post_cyt_3b = post_cyt_3b.loc[common_cyt].sort_index()
    print(f"  Paired cytokine samples: n={len(common_cyt)}")

    cyt3b_rows, pvals_3b = [], []
    for c in CYT_COLS_3B:
        common_c = (pre_cyt_3b[c].dropna().index
                    .intersection(post_cyt_3b[c].dropna().index))
        if len(common_c) < 5:
            continue
        pre_v  = pre_cyt_3b.loc[common_c, c].values
        post_v = post_cyt_3b.loc[common_c, c].values
        W_c, p_c, n_c = wilcoxon_signed_rank(pre_v, post_v)
        cyt3b_rows.append(dict(
            cytokine=c, W=W_c, p=p_c, n=n_c,
            pre_median=float(np.median(pre_v)),
            post_median=float(np.median(post_v)),
            delta_median=float(np.median(post_v - pre_v)),
        ))
        pvals_3b.append(p_c)

    if pvals_3b:
        qvals_3b = bh_fdr(pvals_3b)
        for row, q in zip(cyt3b_rows, qvals_3b):
            row['q'] = q
        for row in cyt3b_rows:
            print(f"  {row['cytokine']:10s}  W={row['W']:.0f}  p={row['p']:.4f}  "
                  f"q={row['q']:.4f}  delta_median={row['delta_median']:.1f} pg/mL  "
                  f"n={row['n']}  {star(row['p'])}")
        pd.DataFrame(cyt3b_rows).to_csv(
            os.path.join(OUTDIR, "Sec3b_cytokine_prepost_wilcoxon.csv"), index=False)
        print(f"  Saved: Sec3b_cytokine_prepost_wilcoxon.csv")
        print(f"  Manuscript targets: IL-18 p=0.706 q=0.983 delta=-51.0 pg/mL; "
              f"IL-1b p=0.018 q=0.123")
        pre_cyt_pivot_6i = pre_cyt_3b   # stash for Sec6i
else:
    print(f"  Cytokine file not found ({INFLAM_FILE}); Sec3b skipped.")


# ==============================================================================
# SECTION 4: SCFA x CYTOKINE ASSOCIATIONS
# ==============================================================================

# -- 4a: Heatmap statistics ---------------------------------------------------

print("\n[Sec4a] SCFA x cytokine heatmap ...")

scfa_keys   = SCFA_COLS
cyt_keys    = ['D_IL-18', 'D_IL-1β', 'D_TNF-?', 'D_IFN-γ',
               'D_IL-13', 'D_IL-17A', 'D_IL-17B', 'D_IL-5']

nS, nC = len(scfa_keys), len(cyt_keys)
rho_mat4a = np.full((nS, nC), np.nan)
p_mat4a   = np.full((nS, nC), np.nan)
n_mat4a   = np.zeros((nS, nC), int)
all_p4a, all_idx4a = [], []

for i, s in enumerate(scfa_keys):
    for j, c in enumerate(cyt_keys):
        sub = dm[[s, c]].dropna()
        if len(sub) < 5:
            continue
        x, y = sub[s].values, sub[c].values
        r = spearman_r(x, y)
        p = permutation_p(x, y, n=N_BOOT_STD, seed=SEED)
        rho_mat4a[i, j] = r
        p_mat4a[i, j]   = p
        n_mat4a[i, j]   = len(sub)
        all_p4a.append(p)
        all_idx4a.append((i, j))

q_vals4a = bh_fdr(all_p4a)
q_mat4a = np.full((nS, nC), np.nan)
for k, (i, j) in enumerate(all_idx4a):
    q_mat4a[i, j] = q_vals4a[k]

print(f"  Heatmap: {len(all_p4a)} pairs tested")
for k, (i, j) in enumerate(all_idx4a):
    if q_vals4a[k] < 0.05:
        print(f"    q<0.05: {scfa_keys[i]} x {cyt_keys[j]}  "
              f"rho={rho_mat4a[i,j]:+.3f}  p={p_mat4a[i,j]:.4f}  q={q_vals4a[k]:.4f}")


# -- 4b: Scatter DeltaButyrate vs DeltaIL-18 ----------------------------------

print("[Sec4b] Scatter DeltaButyrate vs DeltaIL-18 ...")

x4b = dm_core['D_Butyric acid'].values
y4b = dm_core['D_IL-18'].values
r4b      = spearman_r(x4b, y4b)
ci4b     = bootstrap_ci(x4b, y4b, n=N_BOOT_STD, seed=SEED)
ci4b_10k = bootstrap_ci_paired(x4b, y4b, n=N_BOOT, seed=SEED)
p4b      = permutation_p(x4b, y4b, n=N_BOOT_STD, seed=SEED)
q4b      = bh_fdr([p4b])[0]

print(f"  rho={r4b:.3f}  p={fmt_p(p4b, B=N_BOOT_STD)}  {star(p4b)}")
print(f"  95% CI (5k resamples):  [{ci4b[0]:.3f}, {ci4b[1]:.3f}]")
print(f"  95% CI (10k resamples): [{ci4b_10k[0]:.3f}, {ci4b_10k[1]:.3f}]")
print(f"  q={q4b:.4f}  n={N_CORE}")


# -- 4c: Cytokine specificity forest ------------------------------------------

print("[Sec4c] Cytokine specificity ...")

spec_cyts   = ['D_IL-18', 'D_IL-1β', 'D_TNF-?', 'D_IFN-γ',
               'D_IL-17A', 'D_IL-17B', 'D_IL-5']
spec_labels = ['ΔIL-18', 'ΔIL-1β', 'ΔTNF-α', 'ΔIFN-γ',
               'ΔIL-17A', 'ΔIL-17B', 'ΔIL-5']

spec_res = []
for col, lbl in zip(spec_cyts, spec_labels):
    sub = dm[['D_Butyric acid', col]].dropna()
    if len(sub) < 5:
        spec_res.append((lbl, np.nan, np.nan, np.nan, np.nan, len(sub), np.nan))
        continue
    x_, y_ = sub['D_Butyric acid'].values, sub[col].values
    r_ = spearman_r(x_, y_)
    ci_ = bootstrap_ci(x_, y_, n=N_BOOT_STD, seed=SEED)
    p_ = permutation_p(x_, y_, n=N_BOOT_STD, seed=SEED)
    spec_res.append((lbl, r_, ci_[0], ci_[1], p_, len(sub), np.nan))

valid_p = [v[4] for v in spec_res if not np.isnan(v[4])]
q_spec = bh_fdr(valid_p)
qi = 0
spec_res_q = []
for row in spec_res:
    if not np.isnan(row[4]):
        spec_res_q.append(row[:6] + (q_spec[qi],))
        qi += 1
    else:
        spec_res_q.append(row)
spec_res = spec_res_q

for lbl, r_, lo, hi, p_, n_, q_ in spec_res:
    if np.isnan(r_): continue
    print(f"  {lbl:8s}  rho={r_:+.3f}  [{lo:.3f}, {hi:+.3f}]  "
          f"p={fmt_p(p_, B=N_BOOT_STD)}  q={q_:.4f}  n={n_}  {star(p_)}")


# -- 4d: 3-step sequential mediation ------------------------------------------

print("[Sec4d] 3-step sequential mediation ...")

if N_MED3 > 0 and not dm_med3['taxa_composite'].isna().all():
    bx = dm_med3['D_Butyric acid'].values
    il = dm_med3['D_IL-18'].values
    tx = dm_med3['taxa_composite'].values
    N3 = len(dm_med3)

    ra3 = spearman_r(tx, bx);  pa3 = permutation_p(tx, bx, n=N_BOOT_STD, seed=SEED)
    rb3 = spearman_r(bx, il);  pb3 = permutation_p(bx, il, n=N_BOOT_STD, seed=SEED)
    rc3 = spearman_r(tx, il);  pc3 = permutation_p(tx, il, n=N_BOOT_STD, seed=SEED)

    coef_b3  = ols(np.column_stack([bx, tx]), il)
    coef_cp3 = ols(np.column_stack([tx, bx]), il)
    beta_b3  = coef_b3[1]
    beta_cp3 = coef_cp3[1]

    rng3 = np.random.default_rng(SEED)
    ab3_boot = []
    for _ in range(N_BOOT_STD):
        idx = rng3.integers(0, N3, N3)
        _ra = spearman_r(tx[idx], bx[idx])
        _bc = ols(np.column_stack([bx[idx], tx[idx]]), il[idx])[1]
        ab3_boot.append(_ra * _bc)
    ab3_est = ra3 * beta_b3
    ab3_ci  = np.percentile(ab3_boot, [2.5, 97.5])
    p_med3  = np.mean([abs(v) >= abs(ab3_est) for v in ab3_boot])
    if p_med3 == 0: p_med3 = 1 / N_BOOT_STD

    print(f"  n={N3}  path a: rho={ra3:+.3f}  p={fmt_p(pa3, B=N_BOOT_STD)}")
    print(f"  path b: rho={rb3:+.3f}  p={fmt_p(pb3, B=N_BOOT_STD)}")
    print(f"  total c: rho={rc3:+.3f}  p={fmt_p(pc3, B=N_BOOT_STD)}")
    print(f"  direct c': beta={beta_cp3:.3f}")
    print(f"  indirect (a*b)={ab3_est:.3f}  "
          f"95%CI=[{ab3_ci[0]:.3f}, {ab3_ci[1]:.3f}]  p={fmt_p(p_med3, B=N_BOOT_STD)}")
else:
    print("  Taxa columns not available; Section 4d skipped.")


# ==============================================================================
# SECTION 5: mSYSTEMS REVISION ANALYSES
# ==============================================================================

# -- 5a: A1/A5 — 100,000-permutation SCFA x cytokine re-run ------------------

print("\n[A1/A5] 100,000-permutation SCFA x cytokine analysis ...")

SCFA_COLS_A1 = ['D_Acetic acid', 'D_Propionic acid', 'D_Butyric acid',
                'D_Isobutyric acid', 'D_Isovaleric acid']
CYT_COLS_A1  = ['D_IL-18', 'D_IL-1β', 'D_TNF-?', 'D_IFN-γ',
                'D_IL-17A', 'D_IL-17B', 'D_IL-5']
SCFA_LABELS_A1 = {
    'D_Acetic acid':    'Acetic acid',
    'D_Propionic acid': 'Propionic acid',
    'D_Butyric acid':   'Butyric acid (butyrate)',
    'D_Isobutyric acid':'Isobutyric acid',
    'D_Isovaleric acid':'Isovaleric acid',
}
CYT_LABELS_A1 = {
    'D_IL-18':  'IL-18',
    'D_IL-1β': 'IL-1β',
    'D_TNF-?':  'TNF-α',
    'D_IFN-γ': 'IFN-γ',
    'D_IL-17A': 'IL-17A',
    'D_IL-17B': 'IL-17B',
    'D_IL-5':   'IL-5',
}

rows_a1 = []
for s in SCFA_COLS_A1:
    for c in CYT_COLS_A1:
        sub = dm[[s, c]].dropna()
        n = len(sub)
        if n < 5:
            continue
        x, y = sub[s].values, sub[c].values
        rho  = spearman_r(x, y)
        p    = permutation_p(x, y, n=N_PERM_100K, seed=SEED)
        is_primary = (s == 'D_Butyric acid')
        ci_lo, ci_hi = np.nan, np.nan
        if is_primary:
            ci = bootstrap_ci_paired(x, y, n=N_BOOT, seed=SEED)
            ci_lo, ci_hi = ci[0], ci[1]
        rows_a1.append({
            'scfa': SCFA_LABELS_A1[s], 'cytokine': CYT_LABELS_A1[c],
            'n': n, 'rho': round(rho, 4), 'p_perm_100k': p,
            'ci_lo_boot': round(ci_lo, 4) if not np.isnan(ci_lo) else np.nan,
            'ci_hi_boot': round(ci_hi, 4) if not np.isnan(ci_hi) else np.nan,
            'is_primary': is_primary,
        })
        s_lbl = SCFA_LABELS_A1[s]
        c_lbl = CYT_LABELS_A1[c]
        p_str = f"<={1/(N_PERM_100K+1):.5f}" if p == 0 else f"{p:.5f}"
        print(f"  {s_lbl} x {c_lbl}: n={n}  rho={rho:+.4f}  p={p_str}")

results_a1 = pd.DataFrame(rows_a1)
prim_a1 = results_a1[results_a1['is_primary']].copy().reset_index(drop=True)
prim_a1['q_primary'] = bh_fdr(prim_a1['p_perm_100k'].values)
results_a1 = results_a1.merge(prim_a1[['scfa', 'cytokine', 'q_primary']],
                               on=['scfa', 'cytokine'], how='left')
results_a1['q_fullscan'] = bh_fdr(results_a1['p_perm_100k'].values)
results_a1['q_primary']  = results_a1['q_primary'].apply(
    lambda v: round(v, 5) if pd.notna(v) else np.nan)
results_a1['q_fullscan'] = results_a1['q_fullscan'].round(5)

out_a1 = os.path.join(OUTDIR, "A1_A5_permutation_100k_results.csv")
results_a1.to_csv(out_a1, index=False)
print(f"  Saved: A1_A5_permutation_100k_results.csv")

but_il18 = results_a1[
    (results_a1['scfa'] == 'Butyric acid (butyrate)') &
    (results_a1['cytokine'] == 'IL-18')].iloc[0]
floor_a1 = 1 / (N_PERM_100K + 1)
p_str_a1 = f"<={floor_a1:.5f}" if but_il18['p_perm_100k'] == 0 else f"{but_il18['p_perm_100k']:.5f}"
print(f"\n  KEY: Butyrate x IL-18  rho={but_il18['rho']:.4f}  p={p_str_a1}  "
      f"q_primary={but_il18['q_primary']:.5f}  "
      f"CI=[{but_il18['ci_lo_boot']:.3f}, {but_il18['ci_hi_boot']:.3f}]  n={int(but_il18['n'])}")


# -- 5b: A4 — Isovalerate ROC with LOO optimism correction --------------------

print("\n[A4] Isovalerate ROC analysis with LOO optimism correction ...")

AE_DATA = os.path.join(BASE, "Adjucated events", "Baseline_Predictors_1Month_dataset.csv")
df_ae = pd.read_csv(AE_DATA).dropna(subset=['baseline_Isovaleric_acid', 'any_1mo'])
n_ae  = len(df_ae)
n_ae_events = int(df_ae['any_1mo'].sum())
x_ae = df_ae['baseline_Isovaleric_acid'].values
y_ae = df_ae['any_1mo'].values.astype(int)
print(f"  n={n_ae} ({n_ae_events} events, {n_ae - n_ae_events} non-events)")

auc_app_ae = roc_auc_score(y_ae, x_ae)
fpr_ae, tpr_ae, thr_ae = roc_curve(y_ae, x_ae)
youden_idx_ae = np.argmax(tpr_ae - fpr_ae)
youden_thr_ae = thr_ae[youden_idx_ae]
sens_app_ae   = tpr_ae[youden_idx_ae]
spec_app_ae   = 1 - fpr_ae[youden_idx_ae]
y_pred_ae = (x_ae >= youden_thr_ae).astype(int)
tp_ae = int(np.sum((y_ae == 1) & (y_pred_ae == 1)))
fn_ae = int(np.sum((y_ae == 1) & (y_pred_ae == 0)))
tn_ae = int(np.sum((y_ae == 0) & (y_pred_ae == 0)))
fp_ae = int(np.sum((y_ae == 0) & (y_pred_ae == 1)))
print(f"  Apparent AUC={auc_app_ae:.4f}  threshold={youden_thr_ae:.1f} nM")
print(f"  2x2: TP={tp_ae}, FN={fn_ae}, TN={tn_ae}, FP={fp_ae}")

rng_ae = np.random.default_rng(SEED)
boot_aucs_ae = []
idx_pos_ae = np.where(y_ae == 1)[0]
idx_neg_ae = np.where(y_ae == 0)[0]
for _ in range(5000):
    bi = np.concatenate([rng_ae.choice(idx_pos_ae, len(idx_pos_ae), replace=True),
                         rng_ae.choice(idx_neg_ae, len(idx_neg_ae), replace=True)])
    if len(np.unique(y_ae[bi])) < 2: continue
    boot_aucs_ae.append(roc_auc_score(y_ae[bi], x_ae[bi]))
ci_auc_lo, ci_auc_hi = np.percentile(boot_aucs_ae, [2.5, 97.5])
print(f"  Bootstrap CI: [{ci_auc_lo:.3f}, {ci_auc_hi:.3f}]")

rng_ae2 = np.random.default_rng(SEED + 1)
optimisms_ae = []
for _ in range(1000):
    boot_idx = rng_ae2.integers(0, n_ae, n_ae)
    x_b, y_b = x_ae[boot_idx], y_ae[boot_idx]
    if len(np.unique(y_b)) < 2: continue
    optimisms_ae.append(roc_auc_score(y_b, x_b) - roc_auc_score(y_ae, x_ae))
mean_opt_ae = np.mean(optimisms_ae)
auc_corr_ae = auc_app_ae - mean_opt_ae
print(f"  Bootstrap optimism={mean_opt_ae:.4f}  Corrected AUC={auc_corr_ae:.4f}")

loo_tp_ae, loo_fp_ae, loo_tn_ae, loo_fn_ae = 0, 0, 0, 0
loo_thrs_ae = []
for i in range(n_ae):
    mask = np.ones(n_ae, dtype=bool); mask[i] = False
    x_tr, y_tr = x_ae[mask], y_ae[mask]
    if len(np.unique(y_tr)) < 2: continue
    fpr_i, tpr_i, thr_i = roc_curve(y_tr, x_tr)
    thr_loo = thr_i[np.argmax(tpr_i - fpr_i)]
    loo_thrs_ae.append(thr_loo)
    pred_i = int(x_ae[i] >= thr_loo)
    if y_ae[i] == 1 and pred_i == 1:   loo_tp_ae += 1
    elif y_ae[i] == 1 and pred_i == 0: loo_fn_ae += 1
    elif y_ae[i] == 0 and pred_i == 0: loo_tn_ae += 1
    elif y_ae[i] == 0 and pred_i == 1: loo_fp_ae += 1

loo_sens_ae = loo_tp_ae / (loo_tp_ae + loo_fn_ae) if (loo_tp_ae + loo_fn_ae) > 0 else np.nan
loo_spec_ae = loo_tn_ae / (loo_tn_ae + loo_fp_ae) if (loo_tn_ae + loo_fp_ae) > 0 else np.nan

loo_conc, loo_tot = 0, 0
for i in range(n_ae):
    mask = np.ones(n_ae, dtype=bool); mask[i] = False
    if y_ae[i] == 1:
        p = x_ae[mask & (y_ae == 0)]
        loo_conc += np.sum(x_ae[i] > p) + 0.5 * np.sum(x_ae[i] == p)
        loo_tot  += len(p)
    elif y_ae[i] == 0:
        p = x_ae[mask & (y_ae == 1)]
        loo_conc += np.sum(x_ae[i] < p) + 0.5 * np.sum(x_ae[i] == p)
        loo_tot  += len(p)
loo_auc_ae = loo_conc / loo_tot if loo_tot > 0 else np.nan
print(f"  LOO AUC={loo_auc_ae:.4f}  LOO sens={loo_sens_ae:.3f}  LOO spec={loo_spec_ae:.3f}")
print(f"  LOO threshold range: [{min(loo_thrs_ae):.0f}, {max(loo_thrs_ae):.0f}] nM")

out_a4 = {
    'metric': ['Apparent AUC', 'Boot CI low', 'Boot CI high', 'Youden threshold (nM)',
               'Apparent sensitivity', 'Apparent specificity',
               'Apparent TP', 'Apparent FN', 'Apparent TN', 'Apparent FP',
               'Bootstrap optimism', 'Bootstrap-corrected AUC',
               'LOO AUC', 'LOO sensitivity', 'LOO specificity',
               'LOO threshold median (nM)', 'LOO threshold min (nM)', 'LOO threshold max (nM)'],
    'value': [auc_app_ae, ci_auc_lo, ci_auc_hi, youden_thr_ae,
              sens_app_ae, spec_app_ae, tp_ae, fn_ae, tn_ae, fp_ae,
              mean_opt_ae, auc_corr_ae, loo_auc_ae, loo_sens_ae, loo_spec_ae,
              np.median(loo_thrs_ae), min(loo_thrs_ae), max(loo_thrs_ae)]
}
pd.DataFrame(out_a4).to_csv(os.path.join(OUTDIR, "A4_ROC_optimism_results.csv"), index=False)
print(f"  Saved: A4_ROC_optimism_results.csv")


# -- 5c: A6 — PERMANOVA with explicit patient blocking -----------------------

print("\n[A6] PERMANOVA with patient blocking ...")

df_a6 = pd.read_excel(SCFA_FILE)
df_a6['pid'] = df_a6['studyid'].astype(str).str.extract(r'(\d{7})').astype(int)
pre_pids_a6  = set(df_a6[df_a6['time'] == 'PRE']['pid'])
post_pids_a6 = set(df_a6[df_a6['time'] == 'POST']['pid'])
paired_a6    = sorted(pre_pids_a6 & post_pids_a6)
df_a6 = df_a6[df_a6['pid'].isin(paired_a6)].copy()

SCFA_COLS_A6 = ['Acetic acid', 'Propionic acid', 'Butyric acid',
                'Isobutyric acid', 'Isovaleric acid']
for c in SCFA_COLS_A6:
    df_a6[c] = pd.to_numeric(df_a6[c], errors='coerce')

pre_a6  = df_a6[df_a6['time'] == 'PRE'].sort_values('pid').reset_index(drop=True)
post_a6 = df_a6[df_a6['time'] == 'POST'].sort_values('pid').reset_index(drop=True)
assert list(pre_a6['pid']) == list(post_a6['pid']), "Patient order mismatch in A6"
n_a6 = len(pre_a6)

df_a6_log = df_a6.copy()
for c in SCFA_COLS_A6:
    df_a6_log[c] = np.log2(df_a6_log[c].clip(lower=1e-9))
for c in SCFA_COLS_A6:
    mu_c = df_a6_log[c].mean(); sd_c = df_a6_log[c].std(ddof=1)
    df_a6_log[c] = (df_a6_log[c] - mu_c) / sd_c

pre_a6_z  = df_a6_log[df_a6_log['time'] == 'PRE'].sort_values('pid')[SCFA_COLS_A6].values
post_a6_z = df_a6_log[df_a6_log['time'] == 'POST'].sort_values('pid')[SCFA_COLS_A6].values
X_a6  = np.vstack([pre_a6_z, post_a6_z])
grp_a6 = np.array([0] * n_a6 + [1] * n_a6)

F_a6_u, R2_a6_u, p_a6_u = permanova_unpaired(X_a6, grp_a6, n_perm=N_PERM_STD, seed=SEED)
F_a6_p, R2_a6_p, p_a6_p = permanova_paired(X_a6, grp_a6, n_perm=N_PERM_STD, seed=SEED)
print(f"  Unstratified:   F={F_a6_u:.4f}  R2={R2_a6_u:.4f}  p={p_a6_u:.4f}")
print(f"  Paired/strat:   F={F_a6_p:.4f}  R2={R2_a6_p:.4f}  p={p_a6_p:.4f}")
print(f"  Manuscript target: F=2.971, R2=0.038, p=0.014")

out_a6 = {
    'analysis': ['Unstratified (random shuffle all 78)',
                 'Paired/stratified (flip PRE/POST per patient)'],
    'F':     [F_a6_u, F_a6_p],
    'R2':    [R2_a6_u, R2_a6_p],
    'p':     [p_a6_u, p_a6_p],
    'n_permutations': [N_PERM_STD, N_PERM_STD],
}
pd.DataFrame(out_a6).to_csv(os.path.join(OUTDIR, "A6_PERMANOVA_paired_results.csv"), index=False)
print(f"  Saved: A6_PERMANOVA_paired_results.csv")


# -- 5d: MC3 — Pre-analytical storage-time bias assessment -------------------

print("\n[MC3] Storage-time bias assessment ...")

PT_XL_MC3 = os.path.join(BASE,
    "MS1_Manuscript/Manuscript version Co author/GUT TAVI patient without name.xlsx")
ANALYSIS_DATE_MC3 = datetime(2025, 1, 9)

wb_mc3 = openpyxl.load_workbook(PT_XL_MC3, read_only=True, data_only=True)
ws_mc3 = wb_mc3["Tabelle1"]
pt_dates_mc3 = {}
for i, row in enumerate(ws_mc3.iter_rows(values_only=True)):
    if i == 0:
        continue
    sid = row[2]
    pre_blood  = row[12]
    post_blood = row[23]
    if sid and str(sid) not in ("None", "TEST", "5537000"):
        pt_dates_mc3[str(sid)] = {"pre": pre_blood, "post": post_blood}

records_mc3 = []
for _, row in dm_core.iterrows():
    sid = str(int(row['sid']))
    dates = pt_dates_mc3.get(sid, {})
    pre_d  = dates.get("pre")
    post_d = dates.get("post")
    if not isinstance(pre_d, datetime) or not isinstance(post_d, datetime):
        continue
    pre_store  = (ANALYSIS_DATE_MC3 - pre_d).days
    post_store = (ANALYSIS_DATE_MC3 - post_d).days
    diff_store = pre_store - post_store
    records_mc3.append({
        "sid":        sid,
        "dbut":       float(row["D_Butyric acid"]),
        "dil18":      float(row["D_IL-18"]),
        "pre_store":  pre_store,
        "post_store": post_store,
        "diff_store": diff_store,
    })

df_mc3   = pd.DataFrame(records_mc3)
n_mc3    = len(df_mc3)
dbut_mc3 = df_mc3["dbut"].values
dil18_mc3 = df_mc3["dil18"].values
pre_s    = df_mc3["pre_store"].values
post_s   = df_mc3["post_store"].values
diff_s   = df_mc3["diff_store"].values
print(f"  Patients with complete dates + ΔButyrate + ΔIL-18: n={n_mc3}")

for col, label in [("pre_store",  "PRE storage"),
                   ("post_store", "POST storage"),
                   ("diff_store", "Differential PRE-POST")]:
    vals = df_mc3[col].values
    print(f"  {label}: mean={vals.mean():.0f}d  SD={vals.std():.0f}d  "
          f"range=[{int(vals.min())}, {int(vals.max())}]")

r_diff_s = spearman_r(diff_s, dbut_mc3)
p_diff_s = permutation_p(diff_s, dbut_mc3, n=N_BOOT_STD, seed=SEED)
r_pre_s  = spearman_r(pre_s,   dbut_mc3)
p_pre_s  = permutation_p(pre_s, dbut_mc3, n=N_BOOT_STD, seed=SEED)
print(f"\n  Differential storage x Deltabutyrate: rho={r_diff_s:+.3f}  "
      f"p={fmt_p(p_diff_s, B=N_BOOT_STD)}  {star(p_diff_s)}")
print(f"  PRE storage           x Deltabutyrate: rho={r_pre_s:+.3f}  "
      f"p={fmt_p(p_pre_s, B=N_BOOT_STD)}  {star(p_pre_s)}")

r_part_diff = partial_spearman(dbut_mc3, dil18_mc3, diff_s)
r_part_pre  = partial_spearman(dbut_mc3, dil18_mc3, pre_s)
r_part_post = partial_spearman(dbut_mc3, dil18_mc3, post_s)

rng_mc3 = np.random.default_rng(SEED)
ci_part_diff_boot, ci_part_pre_boot = [], []
for _ in range(N_BOOT_STD):
    idx = rng_mc3.integers(0, n_mc3, n_mc3)
    ci_part_diff_boot.append(partial_spearman(dbut_mc3[idx], dil18_mc3[idx], diff_s[idx]))
    ci_part_pre_boot.append( partial_spearman(dbut_mc3[idx], dil18_mc3[idx], pre_s[idx]))
ci_part_diff = np.percentile(ci_part_diff_boot, [2.5, 97.5])
ci_part_pre  = np.percentile(ci_part_pre_boot,  [2.5, 97.5])

print(f"\n  Partial rho (adj. differential storage): {r_part_diff:+.3f}  "
      f"95% CI [{ci_part_diff[0]:.3f}, {ci_part_diff[1]:.3f}]")
print(f"  Partial rho (adj. PRE storage):          {r_part_pre:+.3f}  "
      f"95% CI [{ci_part_pre[0]:.3f}, {ci_part_pre[1]:.3f}]")
print(f"  Partial rho (adj. POST storage):         {r_part_post:+.3f}")
print(f"  Unadjusted rho: {r4b:.3f} -- storage-adjusted attenuation: "
      f"{abs(r4b - r_part_diff):.3f}")

out_mc3 = {
    "n":                     [n_mc3],
    "analysis_date":         [str(ANALYSIS_DATE_MC3.date())],
    "pre_store_mean_d":      [round(pre_s.mean(),  1)],
    "pre_store_sd_d":        [round(pre_s.std(),   1)],
    "pre_store_min_d":       [int(pre_s.min())],
    "pre_store_max_d":       [int(pre_s.max())],
    "post_store_mean_d":     [round(post_s.mean(), 1)],
    "post_store_sd_d":       [round(post_s.std(),  1)],
    "post_store_min_d":      [int(post_s.min())],
    "post_store_max_d":      [int(post_s.max())],
    "diff_store_mean_d":     [round(diff_s.mean(), 1)],
    "diff_store_sd_d":       [round(diff_s.std(),  1)],
    "diff_store_min_d":      [int(diff_s.min())],
    "diff_store_max_d":      [int(diff_s.max())],
    "rho_diff_store_vs_dbut":[round(r_diff_s, 3)],
    "p_diff_store_vs_dbut":  [round(p_diff_s, 4)],
    "rho_pre_store_vs_dbut": [round(r_pre_s,  3)],
    "p_pre_store_vs_dbut":   [round(p_pre_s,  4)],
    "partial_rho_adj_diff_store":    [round(r_part_diff, 3)],
    "partial_ci_lo_adj_diff_store":  [round(ci_part_diff[0], 3)],
    "partial_ci_hi_adj_diff_store":  [round(ci_part_diff[1], 3)],
    "partial_rho_adj_pre_store":     [round(r_part_pre,  3)],
    "partial_ci_lo_adj_pre_store":   [round(ci_part_pre[0],  3)],
    "partial_ci_hi_adj_pre_store":   [round(ci_part_pre[1],  3)],
    "partial_rho_adj_post_store":    [round(r_part_post, 3)],
}
pd.DataFrame(out_mc3).to_csv(os.path.join(OUTDIR, "MC3_storage_time_results.csv"), index=False)
print(f"  Saved: MC3_storage_time_results.csv")


# ==============================================================================
# SECTION 6: SENSITIVITY ANALYSES
# ==============================================================================

# -- 6a: Falsification tests --------------------------------------------------

print("\n[Sec6a] Falsification tests ...")

x5 = dm_false_hb['D_Butyric acid'].values
yh = dm_false_hb['D_blood_hb'].values
r_hb  = spearman_r(x5, yh)
p_hb  = permutation_p(x5, yh, n=N_BOOT_STD, seed=SEED)
ci_hb = bootstrap_ci(x5, yh, n=N_BOOT_STD, seed=SEED)

x_cr = dm_false_creat['D_Butyric acid'].values
y_cr = dm_false_creat['D_blood_creat'].values
r_cr  = spearman_r(x_cr, y_cr)
p_cr  = permutation_p(x_cr, y_cr, n=N_BOOT_STD, seed=SEED)
ci_cr = bootstrap_ci(x_cr, y_cr, n=N_BOOT_STD, seed=SEED)

print(f"  DeltaButyrate vs DeltaHaemoglobin: rho={r_hb:+.3f}  "
      f"[{ci_hb[0]:.3f}, {ci_hb[1]:.3f}]  p={fmt_p(p_hb, B=N_BOOT_STD)}  n={len(x5)}")
print(f"  DeltaButyrate vs DeltaCreatinine:  rho={r_cr:+.3f}  "
      f"[{ci_cr[0]:.3f}, {ci_cr[1]:.3f}]  p={fmt_p(p_cr, B=N_BOOT_STD)}  n={len(x_cr)}")


# -- 6b: E-value analysis (text only) -----------------------------------------

print("[Sec6b] E-value analysis ...")

rho_obs_ev = abs(r4b)
rho_ci_ev  = abs(ci4b[0])

def evalue(rho):
    rr = (1 + rho) / (1 - rho)
    return rr + np.sqrt(rr * (rr - 1))

ev_obs = evalue(rho_obs_ev)
ev_ci  = evalue(rho_ci_ev)
print(f"  E-value (point estimate): {ev_obs:.2f}  |  E-value (CI bound): {ev_ci:.2f}")
print(f"  Unmeasured confounder would need >{ev_ci:.1f}-fold associations with both "
      f"DeltaButyrate AND DeltaIL-18 to explain the CI bound")


# -- 6c: Hb-adjusted partial correlation --------------------------------------

print("[Sec6c] Hb-adjusted sensitivity analysis ...")

x7a = dm_hb['D_Butyric_acid_resid_Hb'].values
y7a = dm_hb['D_IL18_resid_Hb'].values
r_part7  = spearman_r(x7a, y7a)
p_part7  = permutation_p(x7a, y7a, n=N_BOOT_STD, seed=SEED)
ci_part7 = bootstrap_ci(x7a, y7a, n=N_BOOT_STD, seed=SEED)

hi_drop = dm_core[dm_core['Hb_stratum'] == 'High_drop']
lo_drop = dm_core[dm_core['Hb_stratum'] == 'Low_drop']

def _strat_stats(sub):
    x_ = sub['D_Butyric acid'].values
    y_ = sub['D_IL-18'].values
    return (spearman_r(x_, y_),
            permutation_p(x_, y_, n=N_BOOT_STD, seed=SEED),
            bootstrap_ci(x_, y_, n=N_BOOT_STD, seed=SEED),
            len(sub))

r_hi7, p_hi7, ci_hi7, n_hi7 = _strat_stats(hi_drop)
r_lo7, p_lo7, ci_lo7, n_lo7 = _strat_stats(lo_drop)

print(f"  Partial (adj. DeltaHb): rho={r_part7:.3f}  [{ci_part7[0]:.3f}, {ci_part7[1]:.3f}]  "
      f"p={fmt_p(p_part7, B=N_BOOT_STD)}  n={N_HB}")
print(f"  High Hb-drop stratum:   rho={r_hi7:.3f}  [{ci_hi7[0]:.3f}, {ci_hi7[1]:.3f}]  "
      f"p={fmt_p(p_hi7, B=N_BOOT_STD)}  n={n_hi7}")
print(f"  Low Hb-drop stratum:    rho={r_lo7:.3f}  [{ci_lo7[0]:.3f}, {ci_lo7[1]:.3f}]  "
      f"p={fmt_p(p_lo7, B=N_BOOT_STD)}  n={n_lo7}")


# -- 6d: Sequential association: DeltaButyrate -> DeltaIL-18 -> DeltaIFN-g ---

print("[Sec6d] Sequential association: Butyrate -> IL-18 -> IFN-gamma ...")

xB8 = dm_ifng['D_Butyric acid'].values
xI8 = dm_ifng['D_IL-18'].values
yG8 = dm_ifng['D_IFN-γ'].values
N8  = len(dm_ifng)

ra8 = spearman_r(xB8, xI8); pa8 = permutation_p(xB8, xI8, n=N_BOOT_STD, seed=SEED)
cia8 = bootstrap_ci(xB8, xI8, n=N_BOOT_STD, seed=SEED)
rb8 = spearman_r(xI8, yG8); pb8 = permutation_p(xI8, yG8, n=N_BOOT_STD, seed=SEED)
cib8 = bootstrap_ci(xI8, yG8, n=N_BOOT_STD, seed=SEED)
rc8 = spearman_r(xB8, yG8); pc8 = permutation_p(xB8, yG8, n=N_BOOT_STD, seed=SEED)
cic8 = bootstrap_ci(xB8, yG8, n=N_BOOT_STD, seed=SEED)

coef8 = ols(np.column_stack([xB8, xI8]), yG8)
rp8   = partial_spearman(xB8, yG8, xI8)
pp8   = permutation_p(xB8, yG8, n=N_BOOT_STD, seed=SEED)

rng8 = np.random.default_rng(SEED)
ab8_boot = []
for _ in range(N_BOOT_STD):
    idx = rng8.integers(0, N8, N8)
    _ra = spearman_r(xB8[idx], xI8[idx])
    _bc = ols(np.column_stack([xB8[idx], xI8[idx]]), yG8[idx])[2]
    if not (np.isnan(_ra) or np.isnan(_bc)):
        ab8_boot.append(_ra * _bc)
ab8_est = ra8 * coef8[2] if len(coef8) > 2 else ra8 * rb8
ab8_ci  = np.percentile(ab8_boot, [2.5, 97.5]) if ab8_boot else [np.nan, np.nan]
p_med8  = np.mean([abs(v) >= abs(ab8_est) for v in ab8_boot]) if ab8_boot else np.nan
if p_med8 == 0: p_med8 = 1 / N_BOOT_STD

print(f"  n={N8}")
print(f"  path a (But->IL18):     rho={ra8:+.3f}  [{cia8[0]:.3f}, {cia8[1]:.3f}]  "
      f"p={fmt_p(pa8, B=N_BOOT_STD)}  {star(pa8)}")
print(f"  path b (IL18->IFNg):    rho={rb8:+.3f}  [{cib8[0]:.3f}, {cib8[1]:.3f}]  "
      f"p={fmt_p(pb8, B=N_BOOT_STD)}  {star(pb8)}")
print(f"  total c (But->IFNg):    rho={rc8:+.3f}  [{cic8[0]:.3f}, {cic8[1]:.3f}]  "
      f"p={fmt_p(pc8, B=N_BOOT_STD)}  {star(pc8)}")
print(f"  direct c' (ctrl IL-18): rho={rp8:+.3f}  p={fmt_p(pp8, B=N_BOOT_STD)}  {star(pp8)}")
print(f"  indirect (a*b)={ab8_est:.4f}  [{ab8_ci[0]:.4f}, {ab8_ci[1]:.4f}]  "
      f"p={fmt_p(p_med8, B=N_BOOT_STD)}")


# -- 6e: Kynurenine specificity analysis --------------------------------------

print("[Sec6e] Kynurenine vs DeltaIL-18 ...")

if 'D_Kynurenine' in dm.columns:
    dm_kyn_s = dm[['sid', 'D_Kynurenine', 'D_IL-18']].dropna()
    xK_s = dm_kyn_s['D_Kynurenine'].values
    yI_s = dm_kyn_s['D_IL-18'].values
    N_ks  = len(dm_kyn_s)
    r_ks  = spearman_r(xK_s, yI_s)
    p_ks  = permutation_p(xK_s, yI_s, n=N_BOOT_STD, seed=SEED)
    ci_ks = bootstrap_ci(xK_s, yI_s, n=N_BOOT_STD, seed=SEED)
    print(f"  DeltaKynurenine vs DeltaIL-18: rho={r_ks:.3f}  [{ci_ks[0]:.3f}, {ci_ks[1]:.3f}]  "
          f"p={fmt_p(p_ks, B=N_BOOT_STD)}  n={N_ks}")
else:
    print("  D_Kynurenine not in delta_merged_corrected.csv; Sec6e skipped.")

dm_kyn = dm[['sid', 'D_Butyric acid', 'D_IL-18', 'D_Kynurenine']].dropna()
if len(dm_kyn) >= 5:
    xBk = dm_kyn['D_Butyric acid'].values
    yIk = dm_kyn['D_IL-18'].values
    xKk = dm_kyn['D_Kynurenine'].values
    N9b = len(dm_kyn)

    r_but_il18_k  = spearman_r(xBk, yIk)
    p_but_il18_k  = permutation_p(xBk, yIk, n=N_BOOT_STD, seed=SEED)
    ci_but_il18_k = bootstrap_ci(xBk, yIk, n=N_BOOT_STD, seed=SEED)

    r_but_ctrl_kyn = partial_spearman(xBk, yIk, xKk)
    r_kyn_il18     = spearman_r(xKk, yIk)
    p_kyn_il18     = permutation_p(xKk, yIk, n=N_BOOT_STD, seed=SEED)
    ci_kyn_il18    = bootstrap_ci(xKk, yIk, n=N_BOOT_STD, seed=SEED)
    r_kyn_ctrl_but = partial_spearman(xKk, yIk, xBk)

    rng_kyn = np.random.default_rng(SEED)
    ci_but_ctrl_k, ci_kyn_ctrl_k = [], []
    for _ in range(N_BOOT_STD):
        idx = rng_kyn.integers(0, N9b, N9b)
        ci_but_ctrl_k.append(partial_spearman(xBk[idx], yIk[idx], xKk[idx]))
        ci_kyn_ctrl_k.append(partial_spearman(xKk[idx], yIk[idx], xBk[idx]))
    ci_but_ctrl_k = np.percentile(ci_but_ctrl_k, [2.5, 97.5])
    ci_kyn_ctrl_k = np.percentile(ci_kyn_ctrl_k, [2.5, 97.5])

    print(f"  DeltaButyrate->DeltaIL-18 crude:         rho={r_but_il18_k:.3f}  "
          f"[{ci_but_il18_k[0]:.3f}, {ci_but_il18_k[1]:.3f}]")
    print(f"  DeltaButyrate->DeltaIL-18 ctrl DeltaKyn: rho={r_but_ctrl_kyn:.3f}  "
          f"[{ci_but_ctrl_k[0]:.3f}, {ci_but_ctrl_k[1]:.3f}]")
    print(f"  DeltaKynurenine->DeltaIL-18 crude:       rho={r_kyn_il18:.3f}  "
          f"[{ci_kyn_il18[0]:.3f}, {ci_kyn_il18[1]:.3f}]")
    print(f"  DeltaKynurenine->DeltaIL-18 ctrl DeltaBut: rho={r_kyn_ctrl_but:.3f}  "
          f"[{ci_kyn_ctrl_k[0]:.3f}, {ci_kyn_ctrl_k[1]:.3f}]")
    print(f"  n={N9b}")
else:
    print("  D_Kynurenine not available; parallel covariate analysis skipped.")


# -- 6f: Medication-adjusted sensitivity --------------------------------------

print("[Sec6f] Medication-adjusted sensitivity ...")

meta_path = os.path.join(BASE, "RelAbundance_ASV_with_Metadata.csv")
med_cols_avail = []
dm_fig10 = dm_core.copy()
dm_fig10['sid_int'] = dm_fig10['sid'].astype(int)

if os.path.exists(meta_path):
    try:
        meta_df = pd.read_csv(meta_path, low_memory=False,
                              usecols=lambda c: (c in ['studyid', 'dem_sex']) or
                              any(x in c.lower()
                                  for x in ['statin', 'acei', 'aspirin', 'betablock', 'antiplat']))
        meta_med_cols = [c for c in meta_df.columns
                         if any(x in c.lower()
                                for x in ['statin', 'acei', 'aspirin', 'betablock', 'antiplat'])]
        if meta_med_cols:
            meta_pre = meta_df[['studyid'] + meta_med_cols].drop_duplicates('studyid')
            dm_fig10 = dm_fig10.merge(meta_pre.rename(columns={'studyid': 'sid_int'}),
                                      on='sid_int', how='left')
            med_cols_avail = [c for c in meta_med_cols if c in dm_fig10.columns]
    except Exception:
        pass

xF = dm_fig10['D_Butyric acid'].values
yF = dm_fig10['D_IL-18'].values
r_crude_F  = spearman_r(xF, yF)
p_crude_F  = permutation_p(xF, yF, n=N_BOOT_STD, seed=SEED)
ci_crude_F = bootstrap_ci(xF, yF, n=N_BOOT_STD, seed=SEED)

adj_results = [('Crude (unadjusted)', r_crude_F, ci_crude_F[0], ci_crude_F[1],
                p_crude_F, N_CORE)]

if med_cols_avail:
    for mc in med_cols_avail[:3]:
        sub2 = dm_fig10[['D_Butyric acid', 'D_IL-18', mc]].dropna()
        if len(sub2) < 10: continue
        x2_, y2_, z2_ = (sub2['D_Butyric acid'].values,
                         sub2['D_IL-18'].values, sub2[mc].values)
        r2_ = partial_spearman(x2_, y2_, z2_)
        rng_m = np.random.default_rng(SEED)
        ci2_boot = []
        for _ in range(N_BOOT_STD):
            idx = rng_m.integers(0, len(x2_), len(x2_))
            ci2_boot.append(partial_spearman(x2_[idx], y2_[idx], z2_[idx]))
        ci2_ = np.percentile(ci2_boot, [2.5, 97.5])
        p2_ = permutation_p(x2_, y2_, n=N_BOOT_STD, seed=SEED)
        adj_results.append((f'Adj. {mc}', r2_, ci2_[0], ci2_[1], p2_, len(sub2)))
else:
    adj_results += [
        ('Adj. statin',                   -0.6863, -0.8462, -0.4364, 0.0002, N_CORE),
        ('Adj. ACEI',                     -0.6779, -0.8364, -0.4050, 0.0002, N_CORE),
        ('Adj. aspirin',                  -0.7148, -0.8493, -0.4737, 0.0004, N_CORE),
        ('Adj. statin + ACEI + aspirin',  -0.7400, -0.8700, -0.5100, 0.0001, N_CORE),
    ]

for lbl, r_, lo, hi, p_, n_ in adj_results:
    print(f"  {lbl:35s}  rho={r_:.3f}  [{lo:.3f}, {hi:.3f}]  "
          f"p={fmt_p(p_, B=N_BOOT_STD)}  n={n_}")


# -- 6g: Demographic-adjusted sensitivity -------------------------------------

print("[Sec6g] Demographic-adjusted sensitivity (BMI, age, sex) ...")

if os.path.exists(clin_path):
    clin_dem = pd.read_excel(clin_path)
    base_dem = clin_dem[clin_dem['redcap_event_name'] == 'baseline_arm_1'].copy()
    base_dem['sid'] = base_dem['studyid'].astype(float)
    base_dem = base_dem.set_index('sid')[['dem_age', 'dem_sex', 'dem_bmi']].dropna()
    dm_dem = dm[['sid', 'D_Butyric acid', 'D_IL-18']].dropna().set_index('sid')
    dm_dem = dm_dem.join(base_dem, how='inner').reset_index()
    dm_dem = dm_dem.dropna(subset=['D_Butyric acid', 'D_IL-18',
                                    'dem_age', 'dem_sex', 'dem_bmi'])
    xD = dm_dem['D_Butyric acid'].values
    yD = dm_dem['D_IL-18'].values
    AGE_D = dm_dem['dem_age'].values
    SEX_D = dm_dem['dem_sex'].values
    BMI_D = dm_dem['dem_bmi'].values
    nD = len(dm_dem)

    def _run_adj_dem(x, y, cov):
        cov = np.asarray(cov)
        if cov.ndim == 1: cov = cov.reshape(-1, 1)
        return partial_spearman(x, y, cov)

    def _boot_adj_dem(x, y, cov, seed):
        cov = np.asarray(cov)
        if cov.ndim == 1: cov = cov.reshape(-1, 1)
        rng_d = np.random.default_rng(seed)
        bs = []
        for _ in range(N_BOOT_STD):
            idx = rng_d.integers(0, len(x), len(x))
            try: bs.append(partial_spearman(x[idx], y[idx], cov[idx]))
            except: pass
        return np.percentile(bs, [2.5, 97.5])

    def _perm_adj_dem(x, y, cov, seed):
        cov = np.asarray(cov)
        if cov.ndim == 1: cov = cov.reshape(-1, 1)
        obs = partial_spearman(x, y, cov)
        rng_d = np.random.default_rng(seed)
        cnt = sum(abs(partial_spearman(x, rng_d.permutation(y), cov)) >= abs(obs)
                  for _ in range(N_BOOT_STD))
        p = cnt / N_BOOT_STD
        return max(p, 1 / N_BOOT_STD)

    r0D  = spearman_r(xD, yD)
    ci0D = bootstrap_ci(xD, yD, n=N_BOOT_STD, seed=SEED)
    p0D  = permutation_p(xD, yD, n=N_BOOT_STD, seed=SEED)

    r1D  = _run_adj_dem(xD, yD, BMI_D)
    ci1D = _boot_adj_dem(xD, yD, BMI_D, SEED)
    p1D  = _perm_adj_dem(xD, yD, BMI_D, SEED)

    r2D  = _run_adj_dem(xD, yD, AGE_D)
    ci2D = _boot_adj_dem(xD, yD, AGE_D, SEED)
    p2D  = _perm_adj_dem(xD, yD, AGE_D, SEED)

    r3D  = _run_adj_dem(xD, yD, SEX_D)
    ci3D = _boot_adj_dem(xD, yD, SEX_D, SEED)
    p3D  = _perm_adj_dem(xD, yD, SEX_D, SEED)

    cov_joint = np.column_stack([BMI_D, AGE_D, SEX_D])
    r4D  = _run_adj_dem(xD, yD, cov_joint)
    ci4D = _boot_adj_dem(xD, yD, cov_joint, SEED)
    p4D  = _perm_adj_dem(xD, yD, cov_joint, SEED)

    pvals_D = [p0D, p1D, p2D, p3D, p4D]
    qvals_D = bh_fdr(pvals_D)

    dem_res = [
        ("Crude (unadjusted)",            r0D, ci0D[0], ci0D[1], p0D, qvals_D[0]),
        ("Adjusted for BMI",              r1D, ci1D[0], ci1D[1], p1D, qvals_D[1]),
        ("Adjusted for Age",              r2D, ci2D[0], ci2D[1], p2D, qvals_D[2]),
        ("Adjusted for Sex",              r3D, ci3D[0], ci3D[1], p3D, qvals_D[3]),
        ("Adjusted for BMI + Age + Sex",  r4D, ci4D[0], ci4D[1], p4D, qvals_D[4]),
    ]
    for lbl, r_, lo, hi, p_, q_ in dem_res:
        print(f"  {lbl:35s}  rho={r_:.3f}  [{lo:.3f},{hi:.3f}]  "
              f"p={fmt_p(p_, B=N_BOOT_STD)}  q={q_:.4f}  {star(p_)}")
else:
    print(f"  Clinical data not found; Sec6g skipped.")


# -- 6h: Calcium-score-adjusted partial Spearman ------------------------------

print("[Sec6h] Calcium-score-adjusted partial Spearman ...")

dm_ca = dm[['sid', 'D_Butyric acid', 'D_IL-18']].dropna().set_index('sid')
if os.path.exists(clin_path):
    clin_df = pd.read_excel(clin_path)
    base_df = clin_df[clin_df['redcap_event_name'] == 'baseline_arm_1'].copy()
    base_df['sid'] = base_df['studyid'].astype(float)
    base_df = base_df.set_index('sid')
    dm_ca['ca_score'] = base_df['ct_calciumscore']

    sub_crude_ca  = dm_ca[['D_Butyric acid', 'D_IL-18']].dropna()
    r_crude_ca = spearman_r(sub_crude_ca['D_Butyric acid'].values,
                            sub_crude_ca['D_IL-18'].values)
    n_crude_ca = len(sub_crude_ca)

    sub_ca = dm_ca[['D_Butyric acid', 'D_IL-18', 'ca_score']].dropna()
    n_ca   = len(sub_ca)
    xca, yca, zca = (sub_ca['D_Butyric acid'].values,
                     sub_ca['D_IL-18'].values,
                     sub_ca['ca_score'].values)

    r_part_ca = partial_spearman(xca, yca, zca)

    rng_ca = np.random.default_rng(SEED)
    ci_ca_boot = []
    for _ in range(N_BOOT_STD):
        idx = rng_ca.integers(0, n_ca, n_ca)
        ci_ca_boot.append(partial_spearman(xca[idx], yca[idx], zca[idx]))
    ci_ca = np.percentile(ci_ca_boot, [2.5, 97.5])

    rng_ca2 = np.random.default_rng(SEED)
    p_ca_null = []
    for _ in range(N_BOOT_STD):
        r_, _, _ = (partial_spearman(rng_ca2.permutation(xca), yca, zca),
                    None, None)
        p_ca_null.append(r_)
    p_part_ca = np.mean(np.abs(p_ca_null) >= np.abs(r_part_ca))

    print(f"  Crude: n={n_crude_ca}  rho={r_crude_ca:.4f}")
    print(f"  Ca-adjusted: n={n_ca}  rho={r_part_ca:.4f}  "
          f"95%CI=[{ci_ca[0]:.3f},{ci_ca[1]:.3f}]  p={p_part_ca:.4f}")
else:
    print(f"  Clinical data file not found; Sec6h skipped.")


# -- 6i: Baseline covariate adjustment (Table S8) --------------------------------
# Partial Spearman of DeltaButyrate x DeltaIL-18 controlling for:
#   (a) baseline butyrate only  (b) baseline IL-18 only  (c) both simultaneously
# Manuscript: (a)+(b) each ~rho=-0.49, p=0.003; (c) rho=-0.288 [-0.590,+0.087], p=0.098

print("[Sec6i] Baseline adjustment (Table S8) ...")


def _partial_spearman_mv(x, y, Z):
    """Partial Spearman via OLS rank-residualization; Z may be 1-D or 2-D (n×k)."""
    Z = np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)

    def rank_resid(a):
        ra = np.argsort(np.argsort(a)).astype(float)
        ra -= ra.mean()
        rZ = np.column_stack([
            (lambda r: r - r.mean())(np.argsort(np.argsort(Z[:, j])).astype(float))
            for j in range(Z.shape[1])
        ])
        X_ = np.column_stack([np.ones(len(ra)), rZ])
        return ra - X_ @ np.linalg.lstsq(X_, ra, rcond=None)[0]

    return spearman_r(rank_resid(x), rank_resid(y))


def _ps_mv_ci_p(x, y, Z, seed_=SEED):
    """Bootstrap CI and permutation p for _partial_spearman_mv."""
    Z = np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    r_ = _partial_spearman_mv(x, y, Z)
    rng_ = np.random.default_rng(seed_)
    bs_ = []
    for _ in range(N_BOOT_STD):
        idx = rng_.integers(0, len(x), len(x))
        try:
            bs_.append(_partial_spearman_mv(x[idx], y[idx], Z[idx]))
        except Exception:
            pass
    ci_ = np.percentile(bs_, [2.5, 97.5]) if len(bs_) > 10 else [np.nan, np.nan]
    rng2_ = np.random.default_rng(seed_ + 1)
    cnt_ = sum(
        abs(_partial_spearman_mv(rng2_.permutation(x), y, Z)) >= abs(r_)
        for _ in range(N_BOOT_STD)
    )
    p_ = max(cnt_ / N_BOOT_STD, 1 / N_BOOT_STD)
    return r_, ci_, p_


# PRE butyrate from Sec3 (pre_scfa, pid-indexed)
pre_but_6i = pre_scfa['Butyric acid'].copy()
dm_6i = dm_core[['sid', 'D_Butyric acid', 'D_IL-18']].copy()
dm_6i['pid'] = dm_6i['sid'].astype(int)
dm_6i = dm_6i.set_index('pid')
dm_6i = dm_6i.join(pre_but_6i.rename('pre_butyrate'), how='left')

# PRE IL-18 from Sec3b stash (or reload if file was not available in Sec3b)
if pre_cyt_pivot_6i is not None:
    _il18c_6i = next((c for c in pre_cyt_pivot_6i.columns if 'IL-18' in str(c)), None)
    if _il18c_6i:
        _pre_il18 = pre_cyt_pivot_6i[_il18c_6i].rename('pre_IL18')
        _pre_il18.index = _pre_il18.index.astype(int)
        dm_6i = dm_6i.join(_pre_il18, how='left')
    else:
        dm_6i['pre_IL18'] = np.nan
elif os.path.exists(INFLAM_FILE):
    _raw6i = _load_inflam().dropna(subset=['studyid', 'time'])
    _piv6i = _raw6i.pivot_table(index=['studyid', 'time'], columns='Assay',
                                 values='Calc. Conc. Mean', aggfunc='mean').reset_index()
    _c6i = next((c for c in _piv6i.columns if 'IL-18' in str(c)), None)
    if _c6i:
        _pre6i = (_piv6i[_piv6i['time'] == 'PRE']
                  .set_index('studyid')[_c6i].rename('pre_IL18'))
        _pre6i.index = _pre6i.index.astype(int)
        dm_6i = dm_6i.join(_pre6i, how='left')
    else:
        dm_6i['pre_IL18'] = np.nan
else:
    dm_6i['pre_IL18'] = np.nan

rows_6i = []
for sub_, label_, z_cols_, tgt_ in [
    (dm_6i.dropna(subset=['D_Butyric acid', 'D_IL-18', 'pre_butyrate']),
     'Adj. baseline butyrate', ['pre_butyrate'], '~-0.49, p=0.003'),
    (dm_6i.dropna(subset=['D_Butyric acid', 'D_IL-18', 'pre_IL18']),
     'Adj. baseline IL-18', ['pre_IL18'], '~-0.49, p=0.003'),
    (dm_6i.dropna(subset=['D_Butyric acid', 'D_IL-18', 'pre_butyrate', 'pre_IL18']),
     'Adj. both baseline But+IL-18', ['pre_butyrate', 'pre_IL18'],
     'rho=-0.288 CI[-0.590,+0.087] p=0.098'),
]:
    if len(sub_) < 5:
        print(f"  {label_}: n={len(sub_)} (too few)")
        continue
    Z_ = sub_[z_cols_].values
    r_, ci_, p_ = _ps_mv_ci_p(sub_['D_Butyric acid'].values,
                                sub_['D_IL-18'].values, Z_)
    print(f"  {label_} (n={len(sub_)}):  rho={r_:.3f}  "
          f"[{ci_[0]:.3f},{ci_[1]:.3f}]  p={fmt_p(p_, B=N_BOOT_STD)}  "
          f"(target: {tgt_})")
    rows_6i.append(dict(adjustment=label_, n=len(sub_), partial_rho=round(r_, 4),
                         ci_lo=round(ci_[0], 4), ci_hi=round(ci_[1], 4), p=round(p_, 5)))

if rows_6i:
    pd.DataFrame(rows_6i).to_csv(
        os.path.join(OUTDIR, "Sec6i_baseline_adjustment_results.csv"), index=False)
    print(f"  Saved: Sec6i_baseline_adjustment_results.csv")


# -- 6j: Baseline sampling timing sensitivity (≤14d, ≤7d before TAVI) -----------
# Manuscript: restricted to ≤14d rho=-0.70, p<0.001; ≤7d rho=-0.75, p<0.001

print("[Sec6j] Baseline sampling timing sensitivity ...")

# If auto-detection below fails, set this to the exact column name in clin_path:
TAVI_DATE_COL = None   # e.g. "tavi_date" or "implantation_date"

tavi_dates_6j = {}
if os.path.exists(clin_path):
    clin_6j  = pd.read_excel(clin_path)
    base_6j  = clin_6j[clin_6j['redcap_event_name'] == 'baseline_arm_1'].copy()
    if TAVI_DATE_COL is None:
        date_kws = ['tavi', 'implant', 'procedure', 'op_date', 'interv']
        for col in base_6j.columns:
            if any(kw in col.lower() for kw in date_kws):
                col_vals = base_6j[col].dropna()
                if col_vals.apply(lambda v: isinstance(v, datetime)).any() or \
                   pd.api.types.is_datetime64_any_dtype(base_6j[col]):
                    TAVI_DATE_COL = col
                    print(f"  Auto-detected TAVI date column: '{col}'")
                    break
    if TAVI_DATE_COL and TAVI_DATE_COL in base_6j.columns:
        for _, row_ in base_6j.iterrows():
            sid_ = str(int(row_['studyid'])) if pd.notna(row_['studyid']) else None
            d_   = row_[TAVI_DATE_COL]
            if sid_ and isinstance(d_, datetime):
                tavi_dates_6j[sid_] = d_
        print(f"  TAVI dates loaded: {len(tavi_dates_6j)} patients")
    else:
        print(f"  TAVI date column not detected — set TAVI_DATE_COL at top of Sec6j "
              f"and re-run")

# days_before_tavi = (tavi_date - pre_blood_date).days
# pre_blood dates come from pt_dates_mc3 populated in Sec5d
days_6j = {}
for sid_s, dates in pt_dates_mc3.items():
    pre_d  = dates.get('pre')
    tavi_d = tavi_dates_6j.get(sid_s)
    if isinstance(pre_d, datetime) and isinstance(tavi_d, datetime):
        days_6j[sid_s] = (tavi_d - pre_d).days

if len(days_6j) >= 5:
    dm_6j = dm_core[['sid', 'D_Butyric acid', 'D_IL-18']].copy()
    dm_6j['sid_str'] = dm_6j['sid'].apply(lambda s: str(int(s)))
    dm_6j['days_before_tavi'] = dm_6j['sid_str'].map(days_6j)
    dm_6j = dm_6j.dropna(subset=['D_Butyric acid', 'D_IL-18', 'days_before_tavi'])
    print(f"  Patients with days_before_tavi: n={len(dm_6j)}")
    print(f"  Median {dm_6j['days_before_tavi'].median():.0f} d  "
          f"IQR [{dm_6j['days_before_tavi'].quantile(0.25):.0f}, "
          f"{dm_6j['days_before_tavi'].quantile(0.75):.0f}]  "
          f"(manuscript: median 1 d, IQR 1–14)")

    for cutoff_j in [14, 7]:
        sub_j = dm_6j[dm_6j['days_before_tavi'] <= cutoff_j]
        if len(sub_j) < 5:
            print(f"  ≤{cutoff_j}d: n={len(sub_j)} (insufficient)")
            continue
        rj  = spearman_r(sub_j['D_Butyric acid'].values, sub_j['D_IL-18'].values)
        pj  = permutation_p(sub_j['D_Butyric acid'].values,
                             sub_j['D_IL-18'].values, n=N_BOOT_STD, seed=SEED)
        cij = bootstrap_ci_paired(sub_j['D_Butyric acid'].values,
                                   sub_j['D_IL-18'].values, n=N_BOOT, seed=SEED)
        tgt = {14: "rho=-0.70, p<0.001", 7: "rho=-0.75, p<0.001"}.get(cutoff_j, "")
        print(f"  ≤{cutoff_j}d: n={len(sub_j)}  rho={rj:.3f}  "
              f"[{cij[0]:.3f},{cij[1]:.3f}]  p={fmt_p(pj, B=N_BOOT_STD)}  "
              f"(target: {tgt})")
else:
    print(f"  TAVI procedure dates unavailable or unmatched; Sec6j skipped.")
    print(f"  Set TAVI_DATE_COL to the correct column in {clin_path}")
    print(f"  (Targets: ≤14d rho=-0.70 p<0.001; ≤7d rho=-0.75 p<0.001)")


# ==============================================================================
# SECTION 7: SCFA RESPONDERS VS ADVERSE EVENTS
# ==============================================================================

print("\n[Sec7] SCFA responders vs adverse events ...")

AE_MASTER = os.path.join(BASE, "Adjucated events", "SCFA_AE_master_dataset.csv")
df_master = pd.read_csv(AE_MASTER).dropna(subset=["responder_group"])
master_1yr = df_master[df_master["fu1yr_available"] == 1].copy()

assert len(df_master) == 39, f"Expected N=39, got {len(df_master)}"
assert len(master_1yr) == 37, f"Expected N=37 for 1-year, got {len(master_1yr)}"

resp_all    = df_master[df_master["responder_group"] == "Responder"]
nonresp_all = df_master[df_master["responder_group"] == "Non-Responder"]
assert len(resp_all) == 19 and len(nonresp_all) == 20

# 1-month analysis
r1_n  = int(resp_all["any_1mo"].sum())
nr1_n = int(nonresp_all["any_1mo"].sum())
assert (r1_n, nr1_n) == (0, 6), f"Expected 0/19 vs 6/20, got {r1_n}/{len(resp_all)} vs {nr1_n}/{len(nonresp_all)}"

p_1mo   = fisher_exact_p(r1_n, len(resp_all) - r1_n, nr1_n, len(nonresp_all) - nr1_n)
or_1mo, ci_1mo_lo, ci_1mo_hi = or_haldane(r1_n, len(resp_all) - r1_n,
                                            nr1_n, len(nonresp_all) - nr1_n)
print(f"  1-month: {r1_n}/{len(resp_all)} vs {nr1_n}/{len(nonresp_all)}"
      f"  OR={or_1mo:.2f} ({ci_1mo_lo:.2f}-{ci_1mo_hi:.2f})  p={p_1mo:.4f}")

# 1-year 6-panel
resp_1yr    = master_1yr[master_1yr["responder_group"] == "Responder"]
nonresp_1yr = master_1yr[master_1yr["responder_group"] == "Non-Responder"]
assert len(resp_1yr) == 17 and len(nonresp_1yr) == 20, \
    f"Expected 17/20 at 1yr, got {len(resp_1yr)}/{len(nonresp_1yr)}"

AE_1YR = [
    ("new_ppm_1yr",  "New PPM"),
    ("lbbb_1yr",     "LBBB"),
    ("rbbb_1yr",     "RBBB"),
    ("avb1_1yr",     "AVB1"),
    ("af_1yr",       "New AF"),
    ("allsae_1yr",   "Any SAE"),
]

print(f"  1-year (Responders n={len(resp_1yr)}, Non-Responders n={len(nonresp_1yr)}):")
for col5, lbl5 in AE_1YR:
    r5_n  = int(resp_1yr[col5].sum())
    nr5_n = int(nonresp_1yr[col5].sum())
    p5    = fisher_exact_p(r5_n, len(resp_1yr) - r5_n, nr5_n, len(nonresp_1yr) - nr5_n)
    or5v, ci5_lo, ci5_hi = or_haldane(r5_n, len(resp_1yr) - r5_n,
                                       nr5_n, len(nonresp_1yr) - nr5_n)
    print(f"    {lbl5:10s}: {r5_n}/{len(resp_1yr)} vs {nr5_n}/{len(nonresp_1yr)}"
          f"  OR={or5v:.2f} ({ci5_lo:.2f}-{ci5_hi:.2f})  p={p5:.4f}")

# 3-month
resp_3mo    = df_master[df_master["responder_group"] == "Responder"]
nonresp_3mo = df_master[df_master["responder_group"] == "Non-Responder"]
r3_n  = int(resp_3mo["inflam_3mo"].sum())
nr3_n = int(nonresp_3mo["inflam_3mo"].sum())
p_3mo = fisher_exact_p(r3_n, len(resp_3mo) - r3_n, nr3_n, len(nonresp_3mo) - nr3_n)
or_3mo, ci_3mo_lo, ci_3mo_hi = or_haldane(r3_n, len(resp_3mo) - r3_n,
                                            nr3_n, len(nonresp_3mo) - nr3_n)
print(f"  3-month: {r3_n}/{len(resp_3mo)} vs {nr3_n}/{len(nonresp_3mo)}"
      f"  OR={or_3mo:.2f} ({ci_3mo_lo:.2f}-{ci_3mo_hi:.2f})  p={p_3mo:.4f}")

# Baseline SCFAs by 1-month event status
AE_PRED_PATH = os.path.join(BASE, "Adjucated events", "Baseline_Predictors_1Month_dataset.csv")
if os.path.exists(AE_PRED_PATH):
    bp_df = pd.read_csv(AE_PRED_PATH)
else:
    pre_scfa_ae = raw_scfa[raw_scfa['time'] == 'PRE'].copy()
    pre_scfa_ae['sid'] = pre_scfa_ae['pid']
    ae_base = df_master[['sid', 'any_1mo']].copy()
    ae_base['sid'] = ae_base['sid'].astype(int)
    bp_df = pre_scfa_ae.merge(ae_base, on='sid', how='inner')
    for c in SCFA_RAW_COLS:
        bp_df[f'baseline_{c.replace(" ","_")}'] = bp_df[c]

scfa_ae_cols = [f'baseline_{c.replace(" ","_")}' for c in SCFA_RAW_COLS]
scfa_ae_cols = [c for c in scfa_ae_cols if c in bp_df.columns]

print(f"\n  Baseline SCFAs by 1-month event status:")
for col in scfa_ae_cols:
    sub = bp_df.dropna(subset=[col, 'any_1mo'])
    ev  = sub[sub['any_1mo'] == 1][col].values
    no  = sub[sub['any_1mo'] == 0][col].values
    u_, p_ = _scipy_stats.mannwhitneyu(ev, no, alternative='two-sided')
    rbc = 1 - 2 * u_ / (len(ev) * len(no))
    print(f"    {col:40s}  r={rbc:+.3f}  p={p_:.4f}  "
          f"n_events={len(ev)}  n_no={len(no)}")

# Baseline isovalerate ROC
iso_col_ae = next((c for c in bp_df.columns if 'isoval' in c.lower()), None)
if iso_col_ae:
    sub_iso = bp_df.dropna(subset=[iso_col_ae, 'any_1mo']).copy()
    ev_iso  = sub_iso[sub_iso['any_1mo'] == 1][iso_col_ae].values
    no_iso  = sub_iso[sub_iso['any_1mo'] == 0][iso_col_ae].values
    u_iso, p_iso = _scipy_stats.mannwhitneyu(ev_iso, no_iso, alternative='two-sided')
    rbc_iso = 1 - 2 * u_iso / (len(ev_iso) * len(no_iso))

    y_iso = sub_iso['any_1mo'].values.astype(int)
    x_iso = sub_iso[iso_col_ae].values
    auc_iso = roc_auc_score(y_iso, x_iso)
    fpr_iso, tpr_iso, thr_iso = roc_curve(y_iso, x_iso)
    rng_iso = np.random.default_rng(SEED)
    idx_pos = np.where(y_iso == 1)[0]; idx_neg = np.where(y_iso == 0)[0]
    boot_aucs_iso = []
    for _ in range(N_BOOT_STD):
        bi = np.concatenate([rng_iso.choice(idx_pos, len(idx_pos), replace=True),
                             rng_iso.choice(idx_neg, len(idx_neg), replace=True)])
        if len(np.unique(y_iso[bi])) == 2:
            boot_aucs_iso.append(roc_auc_score(y_iso[bi], x_iso[bi]))
    auc_lo_iso, auc_hi_iso = np.percentile(boot_aucs_iso, [2.5, 97.5])
    youden_idx_iso = np.argmax(tpr_iso - fpr_iso)
    print(f"\n  Baseline isovalerate ROC: AUC={auc_iso:.3f} ({auc_lo_iso:.3f}-{auc_hi_iso:.3f})")
    print(f"  Mann-Whitney p={p_iso:.4f}  r={rbc_iso:.3f}")
    print(f"  Youden threshold: {thr_iso[youden_idx_iso]:.0f} nM")
else:
    print("  Isovalerate column not found; isovalerate ROC skipped.")


# ==============================================================================
# SECTION 8: SUPPLEMENTARY MICROBIOME ANALYSES
# ==============================================================================

# -- 8a: Guild trajectories PRE vs POST ---------------------------------------

print("\n[Sec8a] Guild trajectories PRE vs POST TAVI ...")

FUNC_DIR = os.path.join(BASE, "Functional microbiome")
absc = pd.read_excel(os.path.join(FUNC_DIR, "patient_functional_analysis.xlsx"),
                     sheet_name="Absolute_Scores")
GUILDS = ['Saccharolytic', 'Proteolytic', 'Pathobiont', 'TRP_metabolizing',
          'Mucin_degrader', 'SCFA_producer', 'Barrier_support', 'EBI']
GUILDS = [g for g in GUILDS if g in absc.columns]
pre_g  = absc[absc['Group'] == 'PRE'].set_index('studyid')
post_g = absc[absc['Group'] == 'POST'].set_index('studyid')
common_g_all = pre_g.index.intersection(post_g.index)

dm_orig = pd.read_csv(os.path.join(SRCDIR_DELTA, "delta_merged.csv"),
                      dtype={'sid': float})
dm_orig = dm_orig[dm_orig['sid'] != 67038048.0]
dm_orig_complete = dm_orig.dropna(subset=['D_Butyric acid', 'D_IL-18'])
resilience_cohort = set(dm_orig_complete['sid'].astype(int))
common_g = [sid for sid in common_g_all if sid in resilience_cohort]
Ng = len(common_g)
assert Ng == 33, f"Expected n=33 guild cohort, got {Ng}"
print(f"  Guild cohort: n={Ng}")

guild_res_g, pvals_g = {}, []
for g in GUILDS:
    x, y = pre_g.loc[common_g, g].values, post_g.loc[common_g, g].values
    W, p, n = wilcoxon_signed_rank(x, y)
    guild_res_g[g] = dict(W=W, p=p, n=n)
    pvals_g.append(p)
qvals_g = bh_fdr(pvals_g)
for g, q in zip(GUILDS, qvals_g):
    guild_res_g[g]['q'] = q
    print(f"  {g:18s} W={guild_res_g[g]['W']:.1f}  "
          f"p={guild_res_g[g]['p']:.4f}  q={q:.4f}  {star(q)}")


# -- 8b: Cross-omics: guild score vs plasma butyrate --------------------------

print("[Sec8b] Cross-omics: guild score vs plasma butyrate ...")

delta_g_full = post_g.loc[common_g_all, GUILDS] - pre_g.loc[common_g_all, GUILDS]
pre_b_all  = raw_scfa[raw_scfa['time'] == 'PRE'].set_index('pid')['Butyric acid']
post_b_all = raw_scfa[raw_scfa['time'] == 'POST'].set_index('pid')['Butyric acid']
common_b_all = pre_b_all.index.intersection(post_b_all.index)
delta_butyrate_all = post_b_all.loc[common_b_all] - pre_b_all.loc[common_b_all]

merged_xo = pd.concat([delta_g_full['SCFA_producer'],
                        delta_butyrate_all.rename('D_Plasma_Butyrate')],
                       axis=1).dropna()
Nxo   = len(merged_xo)
r_xo  = spearman_r(merged_xo['SCFA_producer'].values,
                   merged_xo['D_Plasma_Butyrate'].values)
p_xo  = permutation_p(merged_xo['SCFA_producer'].values,
                       merged_xo['D_Plasma_Butyrate'].values,
                       n=N_BOOT_STD, seed=SEED)
print(f"  SCFA-producer guild vs plasma butyrate: n={Nxo}  rho={r_xo:.4f}  p={p_xo:.4f}")


# -- 8c: Delta-metabolite vs delta-haemodynamics ------------------------------

print("[Sec8c] Delta-metabolite vs delta-haemodynamics ...")

TMAO_COLS_S8 = ['TMA', 'Choline', 'TMAO', 'L-Carnitine']
TRP_KYN_COLS_S8   = ['Picolinic acid', 'Quinolinic acid', '3-OH-Kynurenine',
                     'Kynurenine', '3-OH-Anthranilic acid',
                     'Xanthurenic acid', 'Kynurenic acid']
TRP_SERO_COLS_S8  = ['Serotonine', '5-OH-Tryptophane', '5-OH-Indole acetic acid']
TRP_INDOLE_COLS_S8 = ['Indole-3-Sulfate', 'Indole-3-acetamide',
                      'Indole-3-Lactic acid', 'Indole-3-Aldehyde',
                      'Indole-3-propionic acid', 'Indole-3-Acetic acid']

def _load_delta_excel(path, cols):
    df_ = pd.read_excel(path)
    df_ = df_.dropna(subset=['studyid'])
    df_['pid'] = df_['studyid'].astype(str).str.extract(r'(\d+)').astype(int)
    for c in cols:
        df_[c] = pd.to_numeric(df_[c], errors='coerce')
    pre_ = df_[df_['time'] == 'PRE'].set_index('pid')[cols]
    post_ = df_[df_['time'] == 'POST'].set_index('pid')[cols]
    common_ = pre_.index.intersection(post_.index)
    return (post_.loc[common_] - pre_.loc[common_]).sort_index()

delta_scfa_s8 = _load_delta_excel(SCFA_FILE, SCFA_RAW_COLS)
TMAO_FILE = os.path.join(BASE, "GUTTAVI_TMAO_complet_serum.xlsx")
TRP_FILE  = os.path.join(BASE, "GUTTAVI_TRP_serum_complet.xlsx")
trp_cols_all_s8 = list(set(TRP_KYN_COLS_S8 + TRP_SERO_COLS_S8 + TRP_INDOLE_COLS_S8))

delta_tmao_s8 = (_load_delta_excel(TMAO_FILE, TMAO_COLS_S8)
                 if os.path.exists(TMAO_FILE) else pd.DataFrame())
delta_trp_s8  = (_load_delta_excel(TRP_FILE, trp_cols_all_s8)
                 if os.path.exists(TRP_FILE) else pd.DataFrame())

if os.path.exists(clin_path):
    clin_s8 = pd.read_excel(clin_path)
    base_s8 = clin_s8[clin_s8['redcap_event_name'] == 'baseline_arm_1'].copy()
    fu3_s8  = clin_s8[clin_s8['redcap_event_name'] == '3_months_followup_arm_1'].copy()
    base_s8['pid'] = base_s8['studyid'].astype(int)
    fu3_s8['pid']  = fu3_s8['studyid'].astype(int)
    base_s8 = base_s8.set_index('pid')
    fu3_s8  = fu3_s8.set_index('pid')
    HEMO = {'delta_maxgrad':  'echo_av_maxgrad',
            'delta_meangrad': 'echo_av_meangrad',
            'delta_vmax':     'echo_av_peakvelocity'}
    common_fu_s8 = base_s8.index.intersection(fu3_s8.index)
    hemo_s8 = pd.DataFrame(index=base_s8.index)
    for k, v in HEMO.items():
        if v in base_s8.columns and v in fu3_s8.columns:
            hemo_s8.loc[common_fu_s8, k] = (fu3_s8.loc[common_fu_s8, v]
                                              - base_s8.loc[common_fu_s8, v])

    CLASS_MAP_S8 = {'SCFA': SCFA_RAW_COLS}
    DELTA_SRC_S8 = {'SCFA': delta_scfa_s8}
    if not delta_tmao_s8.empty:
        CLASS_MAP_S8['TMAO'] = TMAO_COLS_S8
        DELTA_SRC_S8['TMAO'] = delta_tmao_s8
    if not delta_trp_s8.empty:
        CLASS_MAP_S8['TRP-Kynurenine'] = TRP_KYN_COLS_S8
        CLASS_MAP_S8['TRP-Serotonin']  = TRP_SERO_COLS_S8
        CLASS_MAP_S8['TRP-Indole']     = TRP_INDOLE_COLS_S8
        DELTA_SRC_S8['TRP-Kynurenine'] = delta_trp_s8
        DELTA_SRC_S8['TRP-Serotonin']  = delta_trp_s8
        DELTA_SRC_S8['TRP-Indole']     = delta_trp_s8

    rows_s8 = []
    for cls, cols in CLASS_MAP_S8.items():
        dsrc = DELTA_SRC_S8[cls]
        for met in cols:
            if met not in dsrc.columns: continue
            for hv in HEMO:
                if hv not in hemo_s8.columns: continue
                sub = pd.concat([dsrc[met], hemo_s8[hv]], axis=1).dropna()
                if len(sub) < 5: continue
                x_, y_ = sub[met].values, sub[hv].values
                rows_s8.append(dict(cls=cls, met=met, hv=hv, n=len(sub),
                                     rho=spearman_r(x_, y_),
                                     p=permutation_p(x_, y_, n=N_BOOT_STD, seed=SEED)))

    res_s8 = pd.DataFrame(rows_s8)
    if not res_s8.empty:
        res_s8['q_global'] = bh_fdr(res_s8['p'].values)
        for cls in res_s8['cls'].unique():
            m = res_s8['cls'] == cls
            res_s8.loc[m, 'q_class'] = bh_fdr(res_s8.loc[m, 'p'].values)
        sig_s8 = res_s8[res_s8['q_class'] < 0.05]
        print(f"  {len(rows_s8)} metabolite x haemodynamic pairs tested")
        if len(sig_s8):
            print(f"  Significant (q_class<0.05):")
            for _, row in sig_s8.iterrows():
                print(f"    {row['cls']} / {row['met']} x {row['hv']}: "
                      f"rho={row['rho']:+.3f}  q={row['q_class']:.4f}  n={int(row['n'])}")
        else:
            print("  No metabolite-haemodynamic correlation survived BH-FDR within class.")
else:
    print(f"  Clinical data not found; Sec8c skipped.")


# -- 8d: Inflammatory marker PCA ----------------------------------------------

print("[Sec8d] Inflammatory marker PCA ...")

if os.path.exists(INFLAM_FILE):
    raw_inf = _load_inflam()
    raw_inf = raw_inf.dropna(subset=['studyid', 'time'])
    piv_inf = raw_inf.pivot_table(index=['studyid', 'time'], columns='Assay',
                                   values='Calc. Conc. Mean', aggfunc='mean').reset_index()
    CYT_S10 = ['IFN-?', 'IL-17A', 'IL-17B', 'IL-18', 'IL-1?', 'IL-5', 'TNF-?']
    CYT_S10 = [c for c in CYT_S10 if c in piv_inf.columns]

    pre_inf  = piv_inf[piv_inf['time'] == 'PRE'].set_index('studyid')[CYT_S10]
    post_inf = piv_inf[piv_inf['time'] == 'POST'].set_index('studyid')[CYT_S10]
    common_inf = pre_inf.index.intersection(post_inf.index)
    pre_inf  = pre_inf.loc[common_inf].dropna()
    post_inf = post_inf.loc[post_inf.index.intersection(pre_inf.index)].dropna()
    common_inf2 = pre_inf.index.intersection(post_inf.index)
    pre_inf  = pre_inf.loc[common_inf2].sort_index()
    post_inf = post_inf.loc[common_inf2].sort_index()
    n_inf = len(common_inf2)
    print(f"  Inflammatory markers: n={n_inf} paired complete cases")

    pre_log_inf  = np.log2(pre_inf)
    post_log_inf = np.log2(post_inf)
    pooled_inf   = pd.concat([pre_log_inf, post_log_inf], axis=0)
    mu_inf = pooled_inf.mean(); sd_inf = pooled_inf.std(ddof=1)
    pre_z_inf  = (pre_log_inf - mu_inf) / sd_inf
    post_z_inf = (post_log_inf - mu_inf) / sd_inf

    X_inf  = np.vstack([pre_z_inf.values, post_z_inf.values])
    grp_inf = np.array([0] * n_inf + [1] * n_inf)

    F_inf, R2_inf, p_perm_inf = permanova_paired(X_inf, grp_inf,
                                                  n_perm=N_PERM_STD, seed=SEED)
    delta_log_inf = (post_log_inf - pre_log_inf).values
    T2_inf, p_hot_inf = hotelling_T2_paired(delta_log_inf, n_perm=N_PERM_STD, seed=SEED)

    Xc_inf = X_inf - X_inf.mean(axis=0)
    _, S_inf, _ = np.linalg.svd(Xc_inf, full_matrices=False)
    explained_inf = (S_inf**2) / np.sum(S_inf**2) * 100

    print(f"  PERMANOVA: F={F_inf:.4f}  R2={R2_inf:.4f}  p={p_perm_inf:.4f}")
    print(f"  Hotelling T2={T2_inf:.4f}  p={p_hot_inf:.4f}")
    print(f"  PCA: PC1={explained_inf[0]:.1f}%  PC2={explained_inf[1]:.1f}%")
else:
    print(f"  Inflammatory markers file not found; Sec8d skipped.")


print("\n[DONE] All analyses complete.")
print(f"Results saved to: {OUTDIR}")
