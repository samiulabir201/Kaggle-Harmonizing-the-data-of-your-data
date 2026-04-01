"""
Task 4: Ontology source coverage — which ontologies does the pipeline handle vs spec?
"""
import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SPEC_ONTOLOGIES = [
    "PSI-MS",          # Mass spec CVs (MS:xxxxxxx)
    "EFO",             # Experimental Factor Ontology (EFO:xxxxxxx)
    "Unimod",          # Protein modifications (UNIMOD:x)
    "PSI-MOD",         # Protein modifications (MOD:xxxxxxx)
    "Cell Line Ontology",   # (CLO:xxxxxxx)
    "Drosophila anatomy ontology",  # (FBbt:xxxxxxx)
    "Cell Ontology",       # (CL:xxxxxxx)
    "Plant Ontology",      # (PO:xxxxxxx)
    "Uber-anatomy ontology",  # UBERON (UBERON:xxxxxxx)
    "Zebrafish anatomy/development",  # (ZFA:xxxxxxx)
    "Zebrafish developmental stages", # (ZFS:xxxxxxx)
    "FlyBase Developmental Ontology", # (FBdv:xxxxxxx)
    "Rat Strain Ontology",  # (RS:xxxxxxx)
    "ChEBI",               # (CHEBI:xxxxxxx)
    "NCBI organismal classification",  # (NCBITaxon:xxxxxxx)
    "PATO",                # Phenotype and Trait Ontology (PATO:xxxxxxx)
    "PRIDE CV",            # (PRIDE:xxxxxxx)
    "BTO",                 # Brenda Tissue Ontology - common in SDRF
]

with open('E:/Kaggle-Harmonizing-the-data-of-your-data/sdrf_pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

full_source = ''
for c in nb['cells']:
    full_source += ''.join(c['source']) + '\n'

# Search for accession prefixes in the code
ACCESSION_PREFIXES = {
    'MS:': 'PSI-MS',
    'UNIMOD:': 'Unimod',
    'MOD:': 'PSI-MOD',
    'EFO:': 'EFO',
    'CLO:': 'Cell Line Ontology',
    'CL:': 'Cell Ontology',
    'FBbt:': 'Drosophila anatomy ontology',
    'FBdv:': 'FlyBase Developmental Ontology',
    'PO:': 'Plant Ontology',
    'UBERON:': 'Uber-anatomy ontology',
    'ZFA:': 'Zebrafish anatomy',
    'ZFS:': 'Zebrafish developmental stages',
    'RS:': 'Rat Strain Ontology',
    'CHEBI:': 'ChEBI',
    'NCBITaxon:': 'NCBI organismal classification',
    'PATO:': 'PATO',
    'PRIDE:': 'PRIDE CV',
    'BTO:': 'BTO Brenda Tissue',
}

print("ONTOLOGY COVERAGE IN PIPELINE CODE:")
print("="*60)
found_prefixes = {}
for prefix, ontology in ACCESSION_PREFIXES.items():
    count = full_source.count(prefix)
    if count > 0:
        found_prefixes[prefix] = (ontology, count)
        print(f"  FOUND    [{prefix:12s}] {ontology} — {count} references")
    else:
        print(f"  MISSING  [{prefix:12s}] {ontology}")

# Check what the GROUND TRUTH actually uses
print("\n" + "="*60)
print("GROUND TRUTH ACCESSION PREFIX USAGE:")
import pandas as pd, os
from collections import Counter

HARMONIZED_DIR = "E:/Kaggle-Harmonizing-the-data-of-your-data/data/Training_SDRFs/HarmonizedFiles"
import re

prefix_re = re.compile(r'\b([A-Z]+(?:TAXON)?:[0-9]+)\b', re.IGNORECASE)

gt_accessions = Counter()

for fname in os.listdir(HARMONIZED_DIR):
    if not fname.endswith('.csv'):
        continue
    fpath = os.path.join(HARMONIZED_DIR, fname)
    df = pd.read_csv(fpath, dtype=str)
    for col in df.columns:
        for val in df[col].dropna():
            matches = prefix_re.findall(str(val))
            for m in matches:
                prefix = m.split(':')[0].upper() + ':'
                gt_accessions[prefix] += 1

print(f"\nAccession prefixes found in ALL training GT files:")
for prefix, cnt in sorted(gt_accessions.items(), key=lambda x: -x[1]):
    in_code = 'IN CODE' if prefix in [p.upper() for p in ACCESSION_PREFIXES.keys()] else 'MISSING FROM CODE'
    print(f"  {prefix:<15}: {cnt:>8,d} occurrences  [{in_code}]")

# Check ground truth for the specific format used
print("\n" + "="*60)
print("FORMAT SAMPLES from GT (first 5 per accession type):")
from collections import defaultdict
format_samples = defaultdict(list)

for fname in os.listdir(HARMONIZED_DIR):
    if not fname.endswith('.csv'):
        continue
    fpath = os.path.join(HARMONIZED_DIR, fname)
    df = pd.read_csv(fpath, dtype=str)
    for col in df.columns:
        for val in df[col].dropna():
            matches = prefix_re.findall(str(val))
            for m in matches:
                prefix = m.split(':')[0].upper() + ':'
                if len(format_samples[prefix]) < 3:
                    format_samples[prefix].append((col, str(val)[:100]))

for prefix in sorted(format_samples.keys()):
    print(f"\n  {prefix}:")
    for col, ex in format_samples[prefix]:
        print(f"    [{col}] {ex}")
