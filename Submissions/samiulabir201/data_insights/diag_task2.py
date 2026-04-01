"""
Task 2: 'not available' vs 'not applicable' — check how pipeline uses them.
Check frequency of missing-value strings in submission vs ground truth.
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

# Load submission (filter to train PXDs that exist in submission)
sub = pd.read_csv(SUBMISSION_FILE, dtype=str)
sub_train = sub[sub['PXD'].isin(TRAIN_PXDS)].copy()

# Load ground truth
gt_frames = []
for pxd in TRAIN_PXDS:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    if os.path.exists(gt_file):
        df = pd.read_csv(gt_file, dtype=str)
        gt_frames.append(df)

gt_all = pd.concat(gt_frames, ignore_index=True)

def count_missing_vals(df, label):
    """Count all distinct 'missing value' strings across all cells."""
    missing_patterns = Counter()
    MISSING_KEYWORDS = ['not applicable', 'not available', 'na', 'none', 'null', 'n/a', 'unknown', 'not aplicable']

    skip_cols = {'ID', 'PXD', 'Usage', 'Raw Data File'}

    for col in df.columns:
        if col in skip_cols:
            continue
        for val in df[col].dropna():
            val_lower = str(val).strip().lower()
            if val_lower in MISSING_KEYWORDS or val_lower == '':
                missing_patterns[val.strip()] += 1
            elif val_lower.startswith('not ') or val_lower == 'na':
                missing_patterns[val.strip()] += 1

    print(f"\n{label} — Missing Value Strings:")
    for val, cnt in sorted(missing_patterns.items(), key=lambda x: -x[1]):
        print(f"  {repr(val):40s}: {cnt:>8,d}")
    return missing_patterns

gt_counts = count_missing_vals(gt_all, "GROUND TRUTH")
sub_counts = count_missing_vals(sub_train, "OUR SUBMISSION")

# Now check: cases where we put "Not Applicable" but GT has "not available"
print("\n" + "="*60)
print("CASE ANALYSIS: Where we disagree on NA type")

# Load all columns from common PXDs and compare
PRESENT_PXDS = [p for p in TRAIN_PXDS if os.path.exists(os.path.join(HARMONIZED_DIR, f"Harmonized_{p}.csv"))]
PRESENT_SUB_PXDS = sub_train['PXD'].unique().tolist()
ANALYSIS_PXDS = [p for p in PRESENT_PXDS if p in PRESENT_SUB_PXDS]

print(f"\nAnalyzing {len(ANALYSIS_PXDS)} PXDs: {ANALYSIS_PXDS}")

na_type_mismatch = Counter()  # (our_val, gt_val) -> count
col_na_mismatch = Counter()   # col -> count of mismatches

for pxd in ANALYSIS_PXDS:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    gt = pd.read_csv(gt_file, dtype=str)
    sub_pxd = sub_train[sub_train['PXD'] == pxd].copy()

    # Align on Raw Data File
    gt_files = set(gt['Raw Data File'].str.strip())
    sub_files = set(sub_pxd['Raw Data File'].str.strip())
    common_files = gt_files & sub_files

    gt_a = gt[gt['Raw Data File'].str.strip().isin(common_files)].sort_values('Raw Data File').reset_index(drop=True)
    sub_a = sub_pxd[sub_pxd['Raw Data File'].str.strip().isin(common_files)].sort_values('Raw Data File').reset_index(drop=True)

    skip_cols = {'ID', 'PXD', 'Usage', 'Raw Data File'}
    common_cols = (set(gt_a.columns) & set(sub_a.columns)) - skip_cols

    for col in common_cols:
        for i in range(min(len(gt_a), len(sub_a))):
            gt_val = str(gt_a[col].iloc[i]).strip() if i < len(gt_a) else ''
            sub_val = str(sub_a[col].iloc[i]).strip() if i < len(sub_a) else ''

            gt_lower = gt_val.lower()
            sub_lower = sub_val.lower()

            # Check if both are "missing" but different types
            gt_is_na = gt_lower in ['not applicable', 'not available', 'na', 'none', 'not aplicable']
            sub_is_na = sub_lower in ['not applicable', 'not available', 'na', 'none', 'not aplicable']

            if gt_is_na and sub_is_na and gt_lower != sub_lower:
                na_type_mismatch[(sub_val, gt_val)] += 1
                col_na_mismatch[col] += 1

print("\nNA TYPE MISMATCHES (we use X but GT uses Y):")
for (our, gt_v), cnt in sorted(na_type_mismatch.items(), key=lambda x: -x[1]):
    print(f"  OURS={repr(our):25s} GT={repr(gt_v):25s} count={cnt:>5,d}")

print("\nCOLUMNS WITH MOST NA TYPE MISMATCHES:")
for col, cnt in sorted(col_na_mismatch.items(), key=lambda x: -x[1])[:20]:
    print(f"  {col:<50}: {cnt:>5,d}")

# Count how many cells in GT use "not available" vs "not applicable"
print("\n" + "="*60)
print("GROUND TRUTH: exact value breakdown for missing-ish values")
gt_exact = Counter()
for col in gt_all.columns:
    if col in {'ID', 'PXD', 'Usage', 'Raw Data File'}:
        continue
    for val in gt_all[col].dropna():
        v = str(val).strip()
        vl = v.lower()
        if vl in ['not applicable', 'not available', 'na', 'none', 'not aplicable', '']:
            gt_exact[v] += 1

for val, cnt in sorted(gt_exact.items(), key=lambda x: -x[1]):
    print(f"  {repr(val):40s}: {cnt:>8,d}")

print("\nOUR SUBMISSION: exact value breakdown for missing-ish values")
sub_exact = Counter()
for col in sub_train.columns:
    if col in {'ID', 'PXD', 'Usage', 'Raw Data File'}:
        continue
    for val in sub_train[col].dropna():
        v = str(val).strip()
        vl = v.lower()
        if vl in ['not applicable', 'not available', 'na', 'none', 'not aplicable', '']:
            sub_exact[v] += 1

for val, cnt in sorted(sub_exact.items(), key=lambda x: -x[1]):
    print(f"  {repr(val):40s}: {cnt:>8,d}")
