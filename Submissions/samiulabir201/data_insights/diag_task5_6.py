"""
Task 5: BiologicalReplicate — why low precision?
Task 6: Modifications — why always 0?
"""
import pandas as pd
import os
from collections import Counter

TRAIN_PXDS = [
    "PXD000534", "PXD000561", "PXD009815", "PXD003531", "PXD016002",
    "PXD004732", "PXD004683", "PXD011175", "PXD008012", "PXD014145",
    "PXD001468", "PXD002395", "PXD011050", "PXD003209"
]

HARMONIZED_DIR = "E:/Kaggle-Harmonizing-the-data-of-your-data/data/Training_SDRFs/HarmonizedFiles"
SUBMISSION_FILE = "E:/Kaggle-Harmonizing-the-data-of-your-data/data/train_eval_submission.csv"

sub = pd.read_csv(SUBMISSION_FILE, dtype=str)
sub_train = sub[sub['PXD'].isin(TRAIN_PXDS)].copy()

# ===== TASK 5: BiologicalReplicate =====
print("=" * 60)
print("TASK 5: BiologicalReplicate Analysis")
print("=" * 60)

CHECK_PXDS = ['PXD009815', 'PXD004732', 'PXD002395']

for pxd in CHECK_PXDS:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    if not os.path.exists(gt_file):
        print(f"  {pxd}: GT missing")
        continue

    gt = pd.read_csv(gt_file, dtype=str)
    sub_pxd = sub_train[sub_train['PXD'] == pxd].copy()

    if 'Characteristics[BiologicalReplicate]' not in gt.columns:
        print(f"  {pxd}: BiologicalReplicate not in GT")
        continue

    # Align
    gt_files = set(gt['Raw Data File'].str.strip())
    sub_files = set(sub_pxd['Raw Data File'].str.strip())
    common_files = gt_files & sub_files

    gt_a = gt[gt['Raw Data File'].str.strip().isin(common_files)].sort_values('Raw Data File').reset_index(drop=True)
    sub_a = sub_pxd[sub_pxd['Raw Data File'].str.strip().isin(common_files)].sort_values('Raw Data File').reset_index(drop=True)

    col = 'Characteristics[BiologicalReplicate]'

    gt_vals = gt_a[col].tolist() if col in gt_a.columns else ['N/A'] * len(gt_a)
    sub_col = col if col in sub_a.columns else None
    sub_vals = sub_a[col].tolist() if sub_col else ['N/A'] * len(sub_a)

    print(f"\n  {pxd} ({len(common_files)} common files):")
    print(f"  GT unique vals:  {sorted(set(str(v) for v in gt_vals))}")
    print(f"  OUR unique vals: {sorted(set(str(v) for v in sub_vals))}")

    # Show first 10 pairs
    print(f"  First 10 (filename | OUR | GT):")
    for i in range(min(10, len(gt_a))):
        fname = gt_a['Raw Data File'].iloc[i]
        gv = gt_vals[i] if i < len(gt_vals) else 'N/A'
        sv = sub_vals[i] if i < len(sub_vals) else 'N/A'
        match = 'OK' if str(sv).strip().lower() == str(gv).strip().lower() else 'WRONG'
        print(f"    {match} | {fname[:40]:40s} | OURS={sv} | GT={gv}")

    # Count distribution
    gt_counter = Counter(str(v) for v in gt_vals)
    sub_counter = Counter(str(v) for v in sub_vals)
    print(f"  GT distribution:  {dict(sorted(gt_counter.items()))}")
    print(f"  OUR distribution: {dict(sorted(sub_counter.items()))}")

    # Count matches
    matches = sum(1 for s, g in zip(sub_vals, gt_vals) if str(s).strip() == str(g).strip())
    print(f"  Exact matches: {matches}/{len(common_files)} ({100*matches/len(common_files):.0f}%)")

# ===== TASK 6: Modifications =====
print("\n" + "=" * 60)
print("TASK 6: Modification Columns Analysis")
print("=" * 60)

MOD_COLS = [f'Characteristics[Modification]{f".{i}" if i > 0 else ""}' for i in range(7)]

for pxd in ['PXD003531', 'PXD009815', 'PXD001468', 'PXD011175']:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    if not os.path.exists(gt_file):
        continue

    gt = pd.read_csv(gt_file, dtype=str)
    sub_pxd = sub_train[sub_train['PXD'] == pxd].copy()

    if len(sub_pxd) == 0:
        continue

    # Align
    gt_files = set(gt['Raw Data File'].str.strip())
    sub_files = set(sub_pxd['Raw Data File'].str.strip())
    common_files = gt_files & sub_files

    gt_a = gt[gt['Raw Data File'].str.strip().isin(common_files)].sort_values('Raw Data File').reset_index(drop=True)
    sub_a = sub_pxd[sub_pxd['Raw Data File'].str.strip().isin(common_files)].sort_values('Raw Data File').reset_index(drop=True)

    print(f"\n  {pxd}:")

    for mcol in MOD_COLS:
        in_gt = mcol in gt_a.columns
        in_sub = mcol in sub_a.columns

        if not in_gt and not in_sub:
            continue

        gt_vals = gt_a[mcol].dropna().tolist() if in_gt else []
        sub_vals = sub_a[mcol].dropna().tolist() if in_sub else []

        # Get unique non-NA values
        gt_unique = set(v for v in gt_vals if str(v).strip().lower() not in ['not applicable', 'na', 'none', ''])
        sub_unique = set(v for v in sub_vals if str(v).strip().lower() not in ['not applicable', 'na', 'none', ''])

        if gt_unique or sub_unique:
            print(f"\n    {mcol}:")
            if gt_unique:
                print(f"      GT values (up to 3):  {list(gt_unique)[:3]}")
            else:
                print(f"      GT: all NA/not applicable")
            if sub_unique:
                print(f"      OUR values (up to 3): {list(sub_unique)[:3]}")
            else:
                print(f"      OUR: all NA/not applicable")

            # Show comparison for first 3 rows
            print(f"      Row comparison (GT -> OURS):")
            for i in range(min(3, len(gt_a))):
                gv = gt_a[mcol].iloc[i] if in_gt and i < len(gt_a) else 'N/A'
                sv = sub_a[mcol].iloc[i] if in_sub and i < len(sub_a) else 'N/A'
                print(f"        GT:  {str(gv)[:80]}")
                print(f"        SUB: {str(sv)[:80]}")
                if i < 2:
                    print(f"        ---")

# Analyze what the GT MODIFICATION FORMAT looks like more broadly
print("\n" + "=" * 60)
print("MODIFICATION FORMAT ANALYSIS across all training GT:")
print("=" * 60)

import re
mod_format_examples = {}
for fname in os.listdir(HARMONIZED_DIR):
    if not fname.endswith('.csv'):
        continue
    df = pd.read_csv(os.path.join(HARMONIZED_DIR, fname), dtype=str)
    for col in df.columns:
        if 'Modification' not in col:
            continue
        for val in df[col].dropna():
            v = str(val).strip()
            vl = v.lower()
            if vl in ['not applicable', 'na', 'none', '']:
                continue
            if col not in mod_format_examples:
                mod_format_examples[col] = []
            if len(mod_format_examples[col]) < 5:
                mod_format_examples[col].append(v)

for col, examples in sorted(mod_format_examples.items()):
    print(f"\n  {col}:")
    for ex in examples:
        print(f"    {ex}")

# Now check our submission's Modification values
print("\n" + "=" * 60)
print("OUR SUBMISSION Modification values:")
print("=" * 60)

sub_mod_vals = {}
for col in sub_train.columns:
    if 'Modification' not in col:
        continue
    unique_vals = sub_train[col].dropna().unique()
    nontrivial = [v for v in unique_vals if str(v).strip().lower() not in ['not applicable', 'na', 'none', '']]
    if nontrivial:
        sub_mod_vals[col] = nontrivial[:5]

for col, vals in sorted(sub_mod_vals.items()):
    print(f"\n  {col}:")
    for v in vals:
        print(f"    {v}")

# KEY ISSUE: Format mismatch analysis
print("\n" + "=" * 60)
print("FORMAT MISMATCH: GT format vs OUR format for Modification")
print("=" * 60)

print("\nGT Format example (PXD003531, row 1):")
gt_531 = pd.read_csv(os.path.join(HARMONIZED_DIR, 'Harmonized_PXD003531.csv'), dtype=str)
sub_531 = sub_train[sub_train['PXD'] == 'PXD003531'].head(1)
for mcol in MOD_COLS:
    if mcol in gt_531.columns:
        gv = gt_531[mcol].iloc[0]
        print(f"  GT  {mcol}: {gv}")
    if mcol in sub_531.columns:
        sv = sub_531[mcol].iloc[0]
        print(f"  SUB {mcol}: {sv}")
    print()
