# 5-Stage LLM Pipeline for SDRF Metadata Extraction

**Author:** samiulabir201  
**Local F1 Score:** 0.4641 (14-PXD training set)  
**Kaggle Score:** *(pending final submission)*

---

## Method

A fully automated, 5-stage pipeline that extracts SDRF-Proteomics metadata from
ProteomeXchange publication text (PubText JSON/TXT) using two quantized LLMs and
a deterministic normalizer.

### Architecture

```
PubText
  │
  ▼
[Stage 1] Planner — DeepSeek-R1-0528-Qwen3-8B (4-bit NF4)
  Classifies study type (clinical / cell_line / microbiology / other)
  Decides which of 12 annotation groups to extract or skip
  │
  ▼
[Stage 2] Extractor — Qwen3-8B (4-bit NF4)
  Reads publication text in 6 000-char chunks
  Fills structured JSON templates per annotation group:
    bio.organism  bio.disease  bio.cell      bio.subject
    bio.genetics  bio.treatment bio.tumor    bio.experiment
    bio.misc      tech.sample_prep  tech.modifications
    tech.instrument  tech.search   tech.lc
  │
  ▼
[Stage 3] Normalizer — deterministic
  Maps free-text → ontology-controlled terms
    Organisms   → NCBITaxon accessions
    Instruments → PSI-MS accessions  (MS:XXXXXXX)
    Modifications → Unimod / PSI-MOD  (UNIMOD:X)
    Labels      → PRIDE TMT channel accessions
    Separation  → PRIDE CV fractionation terms
  │
  ▼
[Stage 4] Judge — Qwen3-8B (4-bit NF4)
  Reviews normalized values, applies corrections,
  flags inconsistencies (e.g. wrong disease for organism)
  │
  ▼
[Stage 5] Row Builder — deterministic
  Layer 1 — filename parsing: BiologicalReplicate, FractionIdentifier,
            TechnicalReplicate from .raw filenames
  Layer 2 — LLM text literals mapped to SDRF columns
  Layer 3 — ontology-normalised values
  TMT expansion: auto-detects plex factor (6/10/11/16/18) from filename,
                 expands each file into N rows with correct PRIDE channel labels
```

### Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| DeepSeek-R1 for planning | Stronger reasoning for study-type classification and skip-list inference |
| Qwen3-8B for extraction/judging | Fast, high recall across diverse proteomics vocabulary |
| 4-bit NF4 quantization | Both models fit in ~6 GB VRAM on a single GPU |
| Chunked extraction (6 000 chars) | Avoids context overflow on long methods sections |
| Deterministic normalizer | Guarantees consistent ontology accession format; no LLM hallucination on known terms |
| TMT channel expansion | Produces correct multi-row-per-file structure for multiplexed experiments |
| 3-group test split | Runs 15 test PXDs in 3 × 5 batches; avoids OOM on Kaggle free GPU |

---

## Results

### Per-PXD F1 (training evaluation, 14 PXDs)

| PXD | F1 |
|-----|----|
| PXD000561 | 0.875 |
| PXD004683 | 0.515 |
| PXD000534 | 0.464 |
| PXD011175 | 0.431 |
| PXD008012 | 0.423 |
| PXD016002 | 0.364 |
| PXD002395 | 0.326 |
| PXD001468 | 0.295 |
| PXD003531 | 0.267 |
| PXD014145 | 0.265 |
| PXD011050 | 0.255 |
| PXD004732 | 0.255 |
| PXD009815 | 0.252 |
| PXD003209 | 0.240 |
| **Overall** | **0.464** |

### Column-level findings (from `data_insights/`)

Columns scoring **1.0** consistently: `Raw Data File`, `Usage`, `PXD`,
`Characteristics[Organism]`, `Comment[CleavageAgent]` (well-covered PXDs),
`Comment[Instrument]` (where filename carries instrument hint).

Main failure modes identified via diagnostic scripts:

1. **Modification NT= name format** — LLM emits `"Carbamidomethyl (C) fixed"`
   but scoring expects `"Carbamidomethyl"` (similarity 0.75 < 0.80 threshold).
   Fixed in this submission by post-processing in normalizer.

2. **BiologicalReplicate last-resort regex** — trailing number in filenames
   like `QEKAC160601_04.raw` is a fraction number, not a biorep. Fixed by
   checking for fraction indicators before firing last-resort regex.

3. **TMT row expansion** — previous versions produced 1 row per file; now
   auto-detects plex and assigns all N channel labels per file.

4. **Missing PRIDE CV accessions** — `Comment[Separation]` and
   `Comment[FractionationMethod]` now map to `PRIDE:XXXXXXX` terms.

---

## Installation & Usage

```bash
pip install -r requirements.txt
```

### Training mode (evaluate on known PXDs)
```python
# In pipeline.py, set:
TRAINING_MODE = True
GROUP = None
```

### Test mode (generate submission)
Run 3 times, changing `GROUP` each time:

```python
# Run 1
TRAINING_MODE = False
GROUP = 1   # → submission_group1.csv  (PXDs 1–5,  70 rows)

# Run 2
TRAINING_MODE = False
GROUP = 2   # → submission_group2.csv  (PXDs 6–10, 1395 rows)

# Run 3
TRAINING_MODE = False
GROUP = 3   # → submission_group3.csv  (PXDs 11–15, 194 rows)
```

Merge the 3 outputs:
```python
import pandas as pd
df = pd.concat([
    pd.read_csv("submission_group1.csv"),
    pd.read_csv("submission_group2.csv"),
    pd.read_csv("submission_group3.csv"),
]).sort_values("ID").reset_index(drop=True)
df.to_csv("submission.csv", index=False)
```

### Data paths (Kaggle)
Pipeline auto-discovers data under `/kaggle/input/`. Expects:
```
/kaggle/input/.../SampleSubmission.csv
/kaggle/input/.../Test PubText/*.json
/kaggle/input/.../Training_PubText/*.json
/kaggle/input/.../Training_SDRFs/HarmonizedFiles/*.csv
```

---

## Data Insights (`data_insights/`)

Diagnostic scripts written during development to understand failure modes:

| Script | What it analyzes |
|--------|-----------------|
| `diag_task1.py` | Column-by-column F1 breakdown vs ground truth |
| `diag_task2.py` | "not available" vs "not applicable" frequency analysis |
| `diag_task3.py` | Filename pattern coverage (train vs test PXDs) |
| `diag_task4.py` | Ontology prefix coverage (PSI-MS, Unimod, PRIDE CV, etc.) |
| `diag_task5_6.py` | BiologicalReplicate regex failures + Modification format errors |
| `diag_task7_deeper.py` | Row count mismatches, TMT channel analysis, instrument scoring |

Run any script from the repo root:
```bash
python Submissions/samiulabir201/data_insights/diag_task1.py
```

---

## Models

| Role | Model | Quantization |
|------|-------|-------------|
| Planner | `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | 4-bit NF4, fp16 compute |
| Extractor | `Qwen/Qwen3-8B` | 4-bit NF4, fp16 compute |
| Judge | `Qwen/Qwen3-8B` | 4-bit NF4, fp16 compute |

Both models are loaded from HuggingFace Hub at runtime. No model files are stored in this repo.

---

## References

- SDRF-Proteomics specification: [github.com/bigbio/proteomics-sample-metadata](https://github.com/bigbio/proteomics-sample-metadata)
- Ontology sources used: PSI-MS, Unimod, PSI-MOD, PRIDE CV, EFO, NCBITaxon, UBERON, HP, PATO
- Competition: [Kaggle — Harmonizing the Data of Your Data](https://www.kaggle.com/competitions/harmonizing-the-data-of-your-data)
