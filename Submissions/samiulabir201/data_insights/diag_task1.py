"""
Task 1: Score Analysis - WHY is F1 low?
Compare submission vs ground truth for all 14 train PXDs, column by column.
"""
import pandas as pd
import numpy as np
import os
from collections import defaultdict

PY = "/c/Users/samiu/AppData/Local/Programs/Python/Python312/python.exe"

TRAIN_PXDS = [
    "PXD000534", "PXD000561", "PXD009815", "PXD003531", "PXD016002",
    "PXD004732", "PXD004683", "PXD011175", "PXD008012", "PXD014145",
    "PXD001468", "PXD002395", "PXD011050", "PXD003209"
]

HARMONIZED_DIR = "E:/Kaggle-Harmonizing-the-data-of-your-data/data/Training_SDRFs/HarmonizedFiles"
SUBMISSION_FILE = "E:/Kaggle-Harmonizing-the-data-of-your-data/data/train_eval_submission.csv"

# Load submission
sub = pd.read_csv(SUBMISSION_FILE, dtype=str)
sub = sub[sub['PXD'].isin(TRAIN_PXDS)].copy()
print(f"Submission rows for train PXDs: {len(sub)}")
print(f"Submission PXDs found: {sorted(sub['PXD'].unique())}\n")

def normalize_val(v):
    """Normalize value for comparison."""
    if pd.isna(v) or str(v).strip() == '':
        return ''
    return str(v).strip().lower()

def score_column(pred_vals, gt_vals):
    """Token-level F1 for a column across rows."""
    tp = fp = fn = 0
    for p, g in zip(pred_vals, gt_vals):
        p_norm = normalize_val(p)
        g_norm = normalize_val(g)
        if p_norm == g_norm:
            tp += 1
        else:
            if p_norm != '':
                fp += 1
            if g_norm != '':
                fn += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, f1, tp, fp, fn

# Aggregate stats
zero_score_cols = defaultdict(int)  # col -> count of PXDs with f1=0
partial_score_cols = defaultdict(list)  # col -> list of (pxd, f1)
failure_examples = []  # (pxd, col, our_val, gt_val)

pxd_summaries = []

for pxd in TRAIN_PXDS:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    if not os.path.exists(gt_file):
        print(f"MISSING GT: {pxd}")
        continue

    gt = pd.read_csv(gt_file, dtype=str)
    sub_pxd = sub[sub['PXD'] == pxd].copy()

    if len(sub_pxd) == 0:
        print(f"MISSING IN SUBMISSION: {pxd}")
        continue

    # Find common columns (excluding ID, PXD)
    skip_cols = {'ID', 'PXD', 'Usage'}
    gt_cols = set(gt.columns) - skip_cols
    sub_cols = set(sub_pxd.columns) - skip_cols

    # Align on Raw Data File
    gt_files = set(gt['Raw Data File'].str.strip() if 'Raw Data File' in gt.columns else [])
    sub_files = set(sub_pxd['Raw Data File'].str.strip() if 'Raw Data File' in sub_pxd.columns else [])
    common_files = gt_files & sub_files

    gt_aligned = gt[gt['Raw Data File'].str.strip().isin(common_files)].sort_values('Raw Data File').reset_index(drop=True)
    sub_aligned = sub_pxd[sub_pxd['Raw Data File'].str.strip().isin(common_files)].sort_values('Raw Data File').reset_index(drop=True)

    print(f"\n{'='*60}")
    print(f"PXD: {pxd}")
    print(f"  GT rows: {len(gt)}, Sub rows: {len(sub_pxd)}, Common files: {len(common_files)}")
    print(f"  GT cols: {len(gt_cols)}, Sub cols: {len(sub_cols)}")

    col_results = []

    common_cols = (gt_cols & sub_cols) - {'Raw Data File'}
    for col in sorted(common_cols):
        if col not in gt_aligned.columns or col not in sub_aligned.columns:
            continue

        gt_vals = gt_aligned[col].tolist()
        sub_vals = sub_aligned[col].tolist()

        if len(gt_vals) != len(sub_vals):
            continue

        prec, rec, f1, tp, fp, fn = score_column(sub_vals, gt_vals)
        col_results.append((col, prec, rec, f1, tp, fp, fn))

        if f1 == 0:
            zero_score_cols[col] += 1
            # Show example
            for i, (pv, gv) in enumerate(zip(sub_vals, gt_vals)):
                pv_n = normalize_val(pv)
                gv_n = normalize_val(gv)
                if gv_n != '' and pv_n != gv_n:
                    failure_examples.append((pxd, col, pv, gv))
                    break
        elif f1 < 1.0:
            partial_score_cols[col].append((pxd, f1))

    # Sort by f1
    col_results.sort(key=lambda x: x[3])

    zero_cols = [(c, p, r, f) for c, p, r, f, tp, fp, fn in col_results if f == 0]
    partial_cols = [(c, p, r, f) for c, p, r, f, tp, fp, fn in col_results if 0 < f < 1.0]
    perfect_cols = [(c, p, r, f) for c, p, r, f, tp, fp, fn in col_results if f == 1.0]

    print(f"  ZERO F1 cols ({len(zero_cols)}): {[c for c,p,r,f in zero_cols]}")
    print(f"  PARTIAL F1 cols ({len(partial_cols)}): {[(c, round(f,2)) for c,p,r,f in partial_cols]}")
    print(f"  PERFECT cols: {len(perfect_cols)}")

    pxd_summaries.append({
        'pxd': pxd,
        'zero_cols': len(zero_cols),
        'partial_cols': len(partial_cols),
        'perfect_cols': len(perfect_cols),
        'total_common_cols': len(col_results)
    })

print(f"\n{'='*60}")
print("SUMMARY: Columns most frequently scoring ZERO across all PXDs:")
print(f"{'Column':<50} {'#PXDs with F1=0':>15}")
for col, cnt in sorted(zero_score_cols.items(), key=lambda x: -x[1]):
    print(f"  {col:<50} {cnt:>15}")

print(f"\n{'='*60}")
print("FAILURE EXAMPLES (GT has value, we got it wrong):")
for pxd, col, our_val, gt_val in failure_examples[:40]:
    print(f"  [{pxd}] {col}")
    print(f"    OURS: {str(our_val)[:80]}")
    print(f"    GT:   {str(gt_val)[:80]}")

print(f"\n{'='*60}")
print("PXD SUMMARY:")
for s in pxd_summaries:
    pct = s['perfect_cols']/s['total_common_cols']*100 if s['total_common_cols'] > 0 else 0
    print(f"  {s['pxd']}: zero={s['zero_cols']}, partial={s['partial_cols']}, perfect={s['perfect_cols']}/{s['total_common_cols']} ({pct:.0f}%)")
