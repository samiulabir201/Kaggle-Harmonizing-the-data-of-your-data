"""
Task 7: Deeper analysis - coverage gaps, row count mismatches, key format issues
Also: deep dive on specific failure patterns found in Task 1
"""
import pandas as pd
import os
from collections import Counter, defaultdict

TRAIN_PXDS = [
    "PXD000534", "PXD000561", "PXD009815", "PXD003531", "PXD016002",
    "PXD004732", "PXD004683", "PXD011175", "PXD008012", "PXD014145",
    "PXD001468", "PXD002395", "PXD011050", "PXD003209"
]
HARMONIZED_DIR = "E:/Kaggle-Harmonizing-the-data-of-your-data/data/Training_SDRFs/HarmonizedFiles"
SUBMISSION_FILE = "E:/Kaggle-Harmonizing-the-data-of-your-data/data/train_eval_submission.csv"
SAMPLE_SUBMISSION = "E:/Kaggle-Harmonizing-the-data-of-your-data/data/SampleSubmission.csv"

sub = pd.read_csv(SUBMISSION_FILE, dtype=str)
sample_sub = pd.read_csv(SAMPLE_SUBMISSION, dtype=str)

print("=" * 70)
print("A. ROW COUNT MISMATCH ANALYSIS")
print("=" * 70)

sub_train = sub[sub['PXD'].isin(TRAIN_PXDS)]
for pxd in TRAIN_PXDS:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    if not os.path.exists(gt_file):
        print(f"  {pxd}: NO GT FILE")
        continue
    gt = pd.read_csv(gt_file, dtype=str)
    sub_pxd = sub_train[sub_train['PXD'] == pxd]
    sample_pxd = sample_sub[sample_sub['PXD'] == pxd] if 'PXD' in sample_sub.columns else pd.DataFrame()

    gt_rows = len(gt)
    sub_rows = len(sub_pxd)
    sample_rows = len(sample_pxd)

    status = ''
    if sub_rows == 0:
        status = 'MISSING FROM SUBMISSION'
    elif sub_rows < gt_rows:
        status = f'UNDER-REPRESENTED ({sub_rows}/{gt_rows} = {100*sub_rows//gt_rows}%)'
    elif sub_rows == gt_rows:
        status = 'EXACT MATCH'
    else:
        status = f'OVER-REPRESENTED ({sub_rows}/{gt_rows})'

    print(f"  {pxd}: GT={gt_rows:5d}, Sub={sub_rows:5d}, Sample={sample_rows:5d} — {status}")

# PXD016002 and PXD004683 and PXD014145 show row count mismatch - investigate
print("\n\n" + "=" * 70)
print("B. INVESTIGATING ROW COUNT MISMATCHES")
print("=" * 70)

for pxd, issue in [('PXD016002', 'sub has 168, GT has 1008'),
                   ('PXD004683', 'sub has 48, GT has 192'),
                   ('PXD014145', 'sub has 12, GT has 132')]:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    gt = pd.read_csv(gt_file, dtype=str)
    sub_pxd = sub[sub['PXD'] == pxd]

    print(f"\n  {pxd} ({issue}):")

    # Check GT unique files
    gt_unique_files = gt['Raw Data File'].str.strip().unique()
    sub_unique_files = sub_pxd['Raw Data File'].str.strip().unique() if len(sub_pxd) > 0 else []

    print(f"    GT unique files: {len(gt_unique_files)}, sub unique files: {len(sub_unique_files)}")
    print(f"    GT sample files: {gt_unique_files[:3].tolist()}")
    if len(sub_unique_files) > 0:
        print(f"    Sub sample files: list(sub_unique_files[:3])")

    # Check if GT has many rows per file (fractions etc)
    gt_files_per_row = Counter(gt['Raw Data File'].str.strip())
    multi_row_files = {k: v for k, v in gt_files_per_row.items() if v > 1}
    print(f"    GT files with >1 row: {len(multi_row_files)}")
    if multi_row_files:
        sample_multi = list(multi_row_files.items())[:3]
        print(f"    Examples: {sample_multi}")

    # Check FractionIdentifier in GT
    if 'Comment[FractionIdentifier]' in gt.columns:
        frac_vals = gt['Comment[FractionIdentifier]'].unique()
        print(f"    GT FractionIdentifier unique vals: {sorted(str(v) for v in frac_vals[:10])}")

    # Sample sub file handling
    sample_pxd = sample_sub[sample_sub['PXD'] == pxd] if 'PXD' in sample_sub.columns else pd.DataFrame()
    print(f"    SampleSubmission rows for this PXD: {len(sample_pxd)}")

print("\n\n" + "=" * 70)
print("C. INSTRUMENT FORMAT MISMATCH ANALYSIS")
print("=" * 70)

# GT uses AC=MS:xxx;NT=Name format, we use NT=Name;AC=MS:xxx format
gt_instrument_examples = []
sub_instrument_examples = []

for pxd in TRAIN_PXDS:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    if not os.path.exists(gt_file):
        continue
    gt = pd.read_csv(gt_file, dtype=str)
    if 'Comment[Instrument]' in gt.columns:
        for val in gt['Comment[Instrument]'].dropna().unique():
            v = str(val).strip()
            if 'AC=' in v and len(gt_instrument_examples) < 5:
                gt_instrument_examples.append((pxd, v))

for pxd in TRAIN_PXDS:
    sub_pxd = sub[sub['PXD'] == pxd]
    if 'Comment[Instrument]' in sub_pxd.columns:
        for val in sub_pxd['Comment[Instrument]'].dropna().unique():
            v = str(val).strip()
            if 'AC=' in v and v.lower() not in ['not applicable'] and len(sub_instrument_examples) < 5:
                sub_instrument_examples.append((pxd, v))

print("GT Instrument format:")
for pxd, v in gt_instrument_examples:
    print(f"  [{pxd}] {v}")
print("\nOUR Instrument format:")
for pxd, v in sub_instrument_examples:
    print(f"  [{pxd}] {v}")

# GT: AC=MS:1001742;NT=LTQ Orbitrap Velos  (AC first)
# OUR: NT=Q Exactive Plus;AC=MS:1002634    (NT first)
print("\nKEY FINDING: GT uses AC=...;NT=... order. We use NT=...;AC=... order.")
print("This causes exact string mismatch even when content is correct.")

print("\n\n" + "=" * 70)
print("D. CLEAVAGE AGENT FORMAT ANALYSIS")
print("=" * 70)

for pxd in ['PXD003531', 'PXD009815', 'PXD004732']:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    if not os.path.exists(gt_file):
        continue
    gt = pd.read_csv(gt_file, dtype=str)
    sub_pxd = sub[sub['PXD'] == pxd]

    col = 'Characteristics[CleavageAgent]'
    if col not in gt.columns:
        continue

    gt_vals = gt[col].dropna().unique()
    sub_vals = sub_pxd[col].dropna().unique() if col in sub_pxd.columns else []

    print(f"\n  {pxd}:")
    print(f"  GT:  {[v for v in gt_vals if str(v).lower() != 'not applicable'][:3]}")
    print(f"  OUR: {[v for v in sub_vals if str(v).lower() != 'not applicable'][:3]}")

# GT uses "NT=trypsin/P;AC=MS:1001313" but pipeline may use "NT=Trypsin;AC=MS:1001251"
# trypsin/P (full cleavage) vs Trypsin are DIFFERENT enzymes!

print("\n\n" + "=" * 70)
print("E. LABEL FORMAT AND ORDERING ANALYSIS")
print("=" * 70)

for pxd in ['PXD009815', 'PXD004732', 'PXD001468']:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    if not os.path.exists(gt_file):
        continue
    gt = pd.read_csv(gt_file, dtype=str)
    sub_pxd = sub[sub['PXD'] == pxd]

    col = 'Characteristics[Label]'
    if col not in gt.columns:
        continue

    gt_vals = [v for v in gt[col].dropna().unique() if str(v).lower() not in ['not applicable']]
    sub_vals = [v for v in sub_pxd[col].dropna().unique() if str(v).lower() not in ['not applicable']] if col in sub_pxd.columns else []

    print(f"\n  {pxd}:")
    print(f"  GT:  {gt_vals[:3]}")
    print(f"  OUR: {sub_vals[:3]}")

print("\n\n" + "=" * 70)
print("F. IONIZATION TYPE ANALYSIS")
print("=" * 70)

gt_ion_counts = Counter()
sub_ion_counts = Counter()
for pxd in TRAIN_PXDS:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    if not os.path.exists(gt_file):
        continue
    gt = pd.read_csv(gt_file, dtype=str)
    if 'Comment[IonizationType]' in gt.columns:
        for v in gt['Comment[IonizationType]'].dropna():
            gt_ion_counts[str(v).strip()] += 1

    sub_pxd = sub[sub['PXD'] == pxd]
    if 'Comment[IonizationType]' in sub_pxd.columns:
        for v in sub_pxd['Comment[IonizationType]'].dropna():
            sub_ion_counts[str(v).strip()] += 1

print("GT IonizationType distribution:")
for val, cnt in sorted(gt_ion_counts.items(), key=lambda x: -x[1])[:10]:
    print(f"  {repr(val):60s}: {cnt}")

print("\nOUR IonizationType distribution:")
for val, cnt in sorted(sub_ion_counts.items(), key=lambda x: -x[1])[:10]:
    print(f"  {repr(val):60s}: {cnt}")

print("\n\n" + "=" * 70)
print("G. SEPARATION METHOD ANALYSIS")
print("=" * 70)

gt_sep_counts = Counter()
sub_sep_counts = Counter()
for pxd in TRAIN_PXDS:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    if not os.path.exists(gt_file):
        continue
    gt = pd.read_csv(gt_file, dtype=str)
    if 'Comment[Separation]' in gt.columns:
        for v in gt['Comment[Separation]'].dropna():
            gt_sep_counts[str(v).strip()] += 1

    sub_pxd = sub[sub['PXD'] == pxd]
    if 'Comment[Separation]' in sub_pxd.columns:
        for v in sub_pxd['Comment[Separation]'].dropna():
            sub_sep_counts[str(v).strip()] += 1

print("GT Comment[Separation] distribution:")
for val, cnt in sorted(gt_sep_counts.items(), key=lambda x: -x[1])[:10]:
    print(f"  {repr(val):60s}: {cnt}")

print("\nOUR Comment[Separation] distribution:")
for val, cnt in sorted(sub_sep_counts.items(), key=lambda x: -x[1])[:10]:
    print(f"  {repr(val):60s}: {cnt}")

print("\n\n" + "=" * 70)
print("H. FRAGMENT MASS TOLERANCE ANALYSIS")
print("=" * 70)

gt_fmt_counts = Counter()
sub_fmt_counts = Counter()
for pxd in TRAIN_PXDS:
    gt_file = os.path.join(HARMONIZED_DIR, f"Harmonized_{pxd}.csv")
    if not os.path.exists(gt_file):
        continue
    gt = pd.read_csv(gt_file, dtype=str)
    if 'Comment[FragmentMassTolerance]' in gt.columns:
        for v in gt['Comment[FragmentMassTolerance]'].dropna():
            gt_fmt_counts[str(v).strip()] += 1

    sub_pxd = sub[sub['PXD'] == pxd]
    if 'Comment[FragmentMassTolerance]' in sub_pxd.columns:
        for v in sub_pxd['Comment[FragmentMassTolerance]'].dropna():
            sub_fmt_counts[str(v).strip()] += 1

print("GT Comment[FragmentMassTolerance] distribution (top 10):")
for val, cnt in sorted(gt_fmt_counts.items(), key=lambda x: -x[1])[:10]:
    print(f"  {repr(val):30s}: {cnt}")

print("\nOUR Comment[FragmentMassTolerance] distribution (top 10):")
for val, cnt in sorted(sub_fmt_counts.items(), key=lambda x: -x[1])[:10]:
    print(f"  {repr(val):30s}: {cnt}")

print("\n\n" + "=" * 70)
print("I. EVAL METRICS CSV ANALYSIS")
print("=" * 70)

# Load the eval metrics from the provided path
metrics_path = "C:/Users/samiu/Downloads/eval_metrics (2).csv"
if os.path.exists(metrics_path):
    metrics = pd.read_csv(metrics_path)
    print(f"Eval metrics loaded: {len(metrics)} rows, {len(metrics.columns)} cols")
    print(f"Columns: {metrics.columns.tolist()}")
    print(f"\nHead:")
    print(metrics.head(10).to_string())
else:
    print(f"NOT FOUND: {metrics_path}")

    # Try alternate location
    for path in ["E:/Kaggle-Harmonizing-the-data-of-your-data/data/train_eval_metrics.csv",
                 "E:/Kaggle-Harmonizing-the-data-of-your-data/data/partial_eval_metrics.csv",
                 "E:/Kaggle-Harmonizing-the-data-of-your-data/data/detailed_evaluation_metrics.csv"]:
        if os.path.exists(path):
            print(f"Found alternate: {path}")
            m = pd.read_csv(path)
            print(m.head(20).to_string())
            print("\nWorst precision cols:")
            if 'precision' in m.columns:
                print(m.nsmallest(20, 'precision')[['column', 'precision', 'recall', 'f1']].to_string() if 'column' in m.columns else m.nsmallest(20, 'precision').to_string())
            break
