"""
Task 3: Filename layer (Layer 1) - deterministic pattern coverage.
Analyze filename patterns in training vs test PXDs.
"""
import pandas as pd
import os
import re
from collections import Counter, defaultdict

HARMONIZED_DIR = "E:/Kaggle-Harmonizing-the-data-of-your-data/data/Training_SDRFs/HarmonizedFiles"
SAMPLE_SUBMISSION = "E:/Kaggle-Harmonizing-the-data-of-your-data/data/SampleSubmission.csv"

def extract_patterns(filename):
    """Extract key patterns from a filename."""
    name = str(filename).strip()
    patterns = {}

    # Extension
    if '.' in name:
        ext = name.rsplit('.', 1)[-1].lower()
        patterns['extension'] = ext
    else:
        patterns['extension'] = 'none'

    # Prefix pattern (first segment before underscore or digit run)
    base = name.rsplit('.', 1)[0] if '.' in name else name
    # Get prefix (alpha characters at start)
    prefix_match = re.match(r'^([A-Za-z]+)', base)
    patterns['alpha_prefix'] = prefix_match.group(1).upper() if prefix_match else 'NONE'

    # Naming style
    if '_' in base:
        patterns['style'] = 'underscore_separated'
    elif '-' in base:
        patterns['style'] = 'dash_separated'
    else:
        patterns['style'] = 'no_separator'

    # Check for common prefixes
    name_upper = base.upper()
    if name_upper.startswith('F0'):
        patterns['prefix_type'] = 'F0xxx_numeric'
    elif re.match(r'^[A-Z]{2,5}\d', name_upper):
        patterns['prefix_type'] = 'alpha_then_digit'
    elif re.match(r'^\d{8}_', name_upper):
        patterns['prefix_type'] = 'date_prefix_YYYYMMDD'
    elif re.match(r'^\d{6}_', name_upper):
        patterns['prefix_type'] = 'date_prefix_YYMMDD'
    else:
        patterns['prefix_type'] = 'other'

    # Fraction pattern
    frac_match = re.search(r'[Ff](\d+)[_\.]', name)
    patterns['has_fraction'] = bool(frac_match)

    # Run/replicate numbers
    patterns['has_run_num'] = bool(re.search(r'[Rr]un[\s_]?\d+|_r\d+_|_Rep\d+', name))

    return patterns

# Load ALL training harmonized files
print("="*60)
print("TRAINING DATA - Filename Pattern Analysis")
print("="*60)

train_files_by_pxd = {}
all_train_patterns = defaultdict(Counter)
ext_counter = Counter()
style_counter = Counter()
prefix_counter = Counter()

all_harmonized = sorted(os.listdir(HARMONIZED_DIR))
print(f"Total harmonized training files: {len(all_harmonized)}")

for fname in all_harmonized:
    if not fname.endswith('.csv'):
        continue
    pxd = fname.replace('Harmonized_', '').replace('.csv', '')
    fpath = os.path.join(HARMONIZED_DIR, fname)
    df = pd.read_csv(fpath, dtype=str)
    if 'Raw Data File' not in df.columns:
        continue

    files = df['Raw Data File'].dropna().str.strip().tolist()
    train_files_by_pxd[pxd] = files

    for f in files:
        p = extract_patterns(f)
        ext_counter[p['extension']] += 1
        style_counter[p['style']] += 1
        prefix_counter[p['prefix_type']] += 1

print("\nExtension distribution (training):")
for ext, cnt in ext_counter.most_common():
    print(f"  .{ext}: {cnt}")

print("\nNaming style distribution (training):")
for style, cnt in style_counter.most_common():
    print(f"  {style}: {cnt}")

print("\nPrefix type distribution (training):")
for pt, cnt in prefix_counter.most_common():
    print(f"  {pt}: {cnt}")

# Per-PXD breakdown for the 14 train PXDs
TRAIN_PXDS = [
    "PXD000534", "PXD000561", "PXD009815", "PXD003531", "PXD016002",
    "PXD004732", "PXD004683", "PXD011175", "PXD008012", "PXD014145",
    "PXD001468", "PXD002395", "PXD011050", "PXD003209"
]

print("\n\nPer-PXD filename examples (training 14):")
for pxd in TRAIN_PXDS:
    if pxd in train_files_by_pxd:
        files = train_files_by_pxd[pxd]
        exts = Counter(extract_patterns(f)['extension'] for f in files)
        print(f"  {pxd}: {len(files)} files, ext={dict(exts)}, examples: {files[:2]}")
    else:
        print(f"  {pxd}: MISSING")

# Load test PXDs from SampleSubmission
print("\n" + "="*60)
print("TEST DATA - Filename Pattern Analysis")
print("="*60)

sample_sub = pd.read_csv(SAMPLE_SUBMISSION, dtype=str)
print(f"Sample submission rows: {len(sample_sub)}")
print(f"Test PXDs: {sorted(sample_sub['PXD'].unique())}")

test_ext_counter = Counter()
test_style_counter = Counter()
test_prefix_counter = Counter()
test_files_by_pxd = defaultdict(list)

for _, row in sample_sub.iterrows():
    pxd = row['PXD']
    fname = row['Raw Data File']
    if pd.isna(fname):
        continue
    p = extract_patterns(fname)
    test_ext_counter[p['extension']] += 1
    test_style_counter[p['style']] += 1
    test_prefix_counter[p['prefix_type']] += 1
    test_files_by_pxd[pxd].append(fname)

print("\nExtension distribution (test):")
for ext, cnt in test_ext_counter.most_common():
    print(f"  .{ext}: {cnt}")

print("\nNaming style distribution (test):")
for style, cnt in test_style_counter.most_common():
    print(f"  {style}: {cnt}")

print("\nPrefix type distribution (test):")
for pt, cnt in test_prefix_counter.most_common():
    print(f"  {pt}: {cnt}")

print("\nPer-PXD filename examples (test):")
for pxd in sorted(test_files_by_pxd.keys()):
    files = test_files_by_pxd[pxd]
    exts = Counter(extract_patterns(f)['extension'] for f in files)
    print(f"  {pxd}: {len(files)} files, ext={dict(exts)}, examples: {files[:3]}")

# Gap analysis: what's in test but not in train?
print("\n" + "="*60)
print("GAP ANALYSIS: Test patterns NOT seen in training")
print("="*60)

train_exts = set(ext_counter.keys())
test_exts = set(test_ext_counter.keys())
new_exts = test_exts - train_exts
print(f"New extensions in test (not in train): {new_exts}")

train_prefixes = set(prefix_counter.keys())
test_prefixes = set(test_prefix_counter.keys())
new_prefixes = test_prefixes - train_prefixes
print(f"New prefix types in test (not in train): {new_prefixes}")

train_styles = set(style_counter.keys())
test_styles = set(test_style_counter.keys())
new_styles = test_styles - train_styles
print(f"New naming styles in test (not in train): {new_styles}")

# Sample filenames from each test PXD for detailed review
print("\nAll test PXD filename samples:")
for pxd in sorted(test_files_by_pxd.keys()):
    files = test_files_by_pxd[pxd]
    print(f"\n  {pxd} ({len(files)} files):")
    for f in files[:5]:
        p = extract_patterns(f)
        print(f"    {f}  => ext={p['extension']}, prefix_type={p['prefix_type']}, style={p['style']}")
    if len(files) > 5:
        print(f"    ... and {len(files)-5} more")
