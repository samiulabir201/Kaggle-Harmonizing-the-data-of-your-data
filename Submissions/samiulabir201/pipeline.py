#!/usr/bin/env python3
"""
SDRF Metadata Extraction Pipeline — Kaggle Edition
Extracted from sdrf_pipeline_colab.ipynb with Kaggle paths.
Run on Kaggle with GPU T4 x2 or P100.
"""
import pathlib, re as _re
from typing import Dict, List, Optional

# ================================================================
# EDIT ONLY THESE TWO SETTINGS
# ================================================================
TRAINING_MODE = True    # True -> run on TRAIN_PXDS only, compute F1
                        # False -> run on ALL test PXDs, write submission.csv

TRAIN_PXDS = [
    "PXD000534",
    "PXD000561",
    'PXD009815', 'PXD003531', 'PXD016002', 'PXD004732', 'PXD004683', 'PXD011175', 'PXD008012', 'PXD014145', 'PXD001468', 'PXD002395', 'PXD011050', 'PXD003209'
]

# ================================================================
# TEST GROUP SETTINGS (for final submission, run 3 times)
# ================================================================
# Set GROUP = None to run all test PXDs (original behavior)
# Set GROUP = 1, 2, or 3 to run 1/3 of the test PXDs
GROUP = 1   # Change to 1, 2, or 3 before each run

# -- Model paths / Hugging Face model IDs -------------------------
QWEN3_PATH    = "Qwen/Qwen3-8B"
DEEPSEEK_PATH = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"

# -- Chunking & generation ----------------------------------------
CHUNK_SIZE     = 6000   # max chars per chunk (no mid-sentence cuts)
MAX_NEW_TOKENS = 2048

# ================================================================
# PATH DISCOVERY  (no edits needed below)
# ================================================================
KAGGLE_INPUT   = pathlib.Path("/kaggle/input")
KAGGLE_WORKING = pathlib.Path("/kaggle/working")
WORKDIR        = KAGGLE_WORKING / "sdrf_pipeline_cache"
WORKDIR.mkdir(exist_ok=True, parents=True)

def find_first_existing(candidates):
    for p in candidates:
        if p.exists():
            return p
    return None

def find_by_name(root, filename):
    hits = sorted(root.rglob(filename))
    return hits[0] if hits else None

def safe_glob(root, pattern):
    return sorted(root.rglob(pattern))

# Competition paths -- "competitions/" prefix is actual Kaggle layout for competition data.
_COMP = "harmonizing-the-data-of-your-data"

SAMPLE_SUB_PATH = find_first_existing([
    KAGGLE_INPUT / "competitions" / _COMP / "SampleSubmission.csv",
    KAGGLE_INPUT / _COMP / "SampleSubmission.csv",
    KAGGLE_INPUT / "SampleSubmission.csv",
]) or find_by_name(KAGGLE_INPUT, "SampleSubmission.csv")

TEST_PUB_ROOT = find_first_existing([
    KAGGLE_INPUT / "competitions" / _COMP / "Test PubText" / "Test PubText",
    KAGGLE_INPUT / _COMP / "Test PubText" / "Test PubText",
    KAGGLE_INPUT / "Test PubText" / "Test PubText",
])
if TEST_PUB_ROOT is None:
    probe = find_by_name(KAGGLE_INPUT, "PXD004010_PubText.json")
    TEST_PUB_ROOT = probe.parent if probe else None

TRAIN_PUB_ROOT = find_first_existing([
    KAGGLE_INPUT / "competitions" / _COMP / "Training_PubText" / "PubText",
    KAGGLE_INPUT / _COMP / "Training_PubText" / "PubText",
    KAGGLE_INPUT / "Training_PubText" / "PubText",
])

TRAIN_SDRF_DIR = find_first_existing([
    KAGGLE_INPUT / "competitions" / _COMP / "Training_SDRFs" / "HarmonizedFiles",
    KAGGLE_INPUT / _COMP / "Training_SDRFs" / "HarmonizedFiles",
    KAGGLE_INPUT / "Training_SDRFs" / "HarmonizedFiles",
])

SCORING_PY_PATH = find_by_name(KAGGLE_INPUT, "Scoring.py")
_schema_hit     = find_by_name(KAGGLE_INPUT, "sdrf_column_schema_breakdown.txt")
SCHEMA_FILE     = _schema_hit if _schema_hit else pathlib.Path("/nonexistent/sdrf_column_schema_breakdown.txt")

# Output paths
OUTPUT_DIR = KAGGLE_WORKING

# Apply group filter for test runs
if not TRAINING_MODE and GROUP is not None:
    _group_size = (len(TEST_PXDS_ALL) + 2) // 3  # ceiling division
    _start = (GROUP - 1) * _group_size
    _end = _start + _group_size
    TEST_PXDS_GROUP = TEST_PXDS_ALL[_start:_end]
    print(f"Group {GROUP}/{3}: running PXDs {_start+1}–{min(_end, len(TEST_PXDS_ALL))} of {len(TEST_PXDS_ALL)}: {TEST_PXDS_GROUP}")
else:
    TEST_PXDS_GROUP = TEST_PXDS_ALL if not TRAINING_MODE else TRAIN_PXDS

# Output CSV path -- includes group number when running a subset
if not TRAINING_MODE and GROUP is not None:
    OUTPUT_CSV = OUTPUT_DIR / f"submission_group{GROUP}.csv"
else:
    OUTPUT_CSV = OUTPUT_DIR / "submission.csv"

CACHE_DIR  = WORKDIR

# All test PXDs from SampleSubmission
import pandas as _pd
assert SAMPLE_SUB_PATH and SAMPLE_SUB_PATH.exists(), f"SampleSubmission.csv not found under {KAGGLE_INPUT}"
_sample_df = _pd.read_csv(SAMPLE_SUB_PATH)
TEST_PXDS_ALL = sorted(_sample_df["PXD"].astype(str).unique())

# Build PXD -> PubText path maps (test PXDs only)
def _build_pub_maps(pxds_filter=None):
    jmap, tmap = {}, {}
    for p in safe_glob(KAGGLE_INPUT, "*_PubText.json"):
        m = _re.search(r"(PXD\d+)_PubText\.json$", p.name)
        if m and (pxds_filter is None or m.group(1) in pxds_filter):
            jmap[m.group(1)] = p
    for p in safe_glob(KAGGLE_INPUT, "*_PubText.txt"):
        m = _re.search(r"(PXD\d+)_PubText\.txt$", p.name)
        if m and (pxds_filter is None or m.group(1) in pxds_filter):
            tmap[m.group(1)] = p
    return jmap, tmap

pub_json_map, pub_txt_map = _build_pub_maps(TEST_PXDS_ALL)

print(f"Mode          : {'TRAINING on ' + str(TRAIN_PXDS) if TRAINING_MODE else 'TEST (all PXDs)'}")
print(f"Data root     : {KAGGLE_INPUT}")
print(f"SampleSub     : {SAMPLE_SUB_PATH}")
print(f"Test PubRoot  : {TEST_PUB_ROOT}")
print(f"Train PubRoot : {TRAIN_PUB_ROOT}")
print(f"Train SDRF    : {TRAIN_SDRF_DIR}")
print(f"Scoring.py    : {SCORING_PY_PATH if SCORING_PY_PATH and SCORING_PY_PATH.exists() else 'not found'}")
print(f"Schema file   : {SCHEMA_FILE if SCHEMA_FILE.exists() else 'not found'}")
print(f"QWEN3         : {QWEN3_PATH}")
print(f"DeepSeek      : {DEEPSEEK_PATH}")
print(f"Pub JSON maps : {len(pub_json_map)} PXDs (test)")
print(f"N test PXDs   : {len(TEST_PXDS_ALL)}")
print(f"Active group  : {GROUP if not TRAINING_MODE else 'N/A (training mode)'}")
print(f"Output CSV    : {OUTPUT_CSV}")
print(f"Cache dir     : {CACHE_DIR}")

# ─────────────────────────────────────────────────────────────────────────

import gc, json, os, re, sys, warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
print("Imports OK | CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())


# ─────────────────────────────────────────────────────────────────────────

def fill_template(template: str, **kwargs) -> str:
    """Replace {key} placeholders. Safe even if template body contains literal { } for JSON examples."""
    result = template
    for key, val in kwargs.items():
        result = result.replace("{" + key + "}", str(val))
    return result


# --------------------------------------------------------------
# TEMPLATE 1 -- PLANNER  (run by DeepSeek R1-8B)
# --------------------------------------------------------------
PLANNER_TEMPLATE = (
    "You are a proteomics study analysis agent.\n\n"
    "Analyze the following section summaries from a proteomics publication and return a routing plan.\n"
    "Return ONLY a JSON object -- no explanation, no markdown, just valid JSON.\n\n"
    "SECTION SUMMARIES:\n"
    "{section_summaries}\n\n"
    "Return JSON with these exact keys:\n"
    "  study_type               : \"clinical\" | \"cell_line\" | \"animal\" | \"microbiology\" | \"other\"\n"
    "  is_cancer_study          : true or false\n"
    "  has_compound_treatment   : true or false  (drug/compound treatment applied to samples?)\n"
    "  has_genetic_modification : true or false  (CRISPR, knockout, transgenic, shRNA?)\n"
    "  has_bait_protein         : true or false  (AP-MS, pull-down, affinity purification?)\n"
    "  has_fractionation        : true or false  (offline SCX, high-pH, gel fractionation?)\n"
    "  has_ptm_enrichment       : true or false  (phospho, ubiquitin, glycan enrichment?)\n"
    "  has_multiplexing         : true or false  (TMT, iTRAQ, SILAC labeling?)\n"
    "  best_bio_sections        : list of section names with most useful sample/biology info\n"
    "                             e.g. [\"ABSTRACT\", \"METHODS\"] -- choose from TITLE,ABSTRACT,INTRO,METHODS,RESULTS\n"
    "  skip_groups              : list of group IDs NOT relevant to this study\n"
    "                             choose from: \"bio.genetics\", \"bio.treatment\", \"bio.tumor\", \"bio.misc\"\n"
    "                             Only skip if you are CERTAIN it is irrelevant.\n"
    "  notes                    : one-sentence study description\n"
)

print("PLANNER_TEMPLATE defined.")


# ─────────────────────────────────────────────────────────────────────────

# --------------------------------------------------------------
# TEMPLATE 2 -- EXTRACTOR  (run by Qwen3-8B)
# Called once per column-group per text chunk.
# --------------------------------------------------------------
EXTRACTOR_TEMPLATE = (
    "You are a scientific metadata extractor for proteomics datasets.\n\n"
    "Extract the metadata fields listed below from the provided text.\n\n"
    "RULES:\n"
    "1. Extract ONLY values explicitly stated in this text. Do NOT infer or hallucinate.\n"
    "2. Return ONLY a valid JSON object. No markdown. No explanation.\n"
    "3. Use EXACTLY the field names in FIELDS TO EXTRACT -- do not rename or omit any.\n"
    "4. Use \"not available\" for any field absent from this text.\n"
    "5. Numbers MUST include units where specified (e.g. \"20 ppm\", \"37 C\", \"40Y\", \"120 min\").\n"
    "6. Modification slots (.1 .2 .3): fill from lowest index first; \"not available\" for unused.\n"
    "7. This may be ONE chunk of a longer text -- extract only what is visible here.\n"
    "8. Multi-value fields: if a field has MULTIPLE distinct values (e.g. both \"cancer\" and \"normal\")\n"
    "   write them separated by \" | \" (e.g. \"cholangiocellular carcinoma | normal\").\n\n"
    "FIELD SCHEMA FOR THIS GROUP:\n"
    "{schema_block}\n\n"
    "TEXT:\n"
    "{section_text}\n\n"
    "FIELDS TO EXTRACT:\n"
    "{field_list}\n"
)
print("EXTRACTOR_TEMPLATE defined.")


# ─────────────────────────────────────────────────────────────────────────

# --------------------------------------------------------------
# TEMPLATE 3 -- JUDGE  (run by Qwen3-8B)
# Validates cross-field consistency after normalization.
# --------------------------------------------------------------
JUDGE_TEMPLATE = (
    "You are a quality-control agent for proteomics metadata.\n\n"
    "Review the extracted metadata for internal consistency errors.\n"
    "Return ONLY a JSON object with correction instructions -- no explanation.\n\n"
    "CONSISTENCY RULES:\n"
    "1. If Label is TMT/iTRAQ, Modification slots must include the labeling mod (e.g. TMT6plex on K).\n"
    "2. If Organism is \"Homo sapiens\", OrganismPart must be a human tissue, not a plant part.\n"
    "3. If Disease is \"not available\", ALL tumor fields (TumorStage, TumorGrade, TumorSite,\n"
    "   TumorSize, TumorCellularity, AnatomicSiteTumor) must also be \"not available\".\n"
    "4. Age must use elapsed-time format: \"40Y\", \"40Y-85Y\", \"8W\". Fix raw years.\n"
    "5. PrecursorMassTolerance and FragmentMassTolerance MUST include units (ppm or Da).\n"
    "   Orbitrap/FT precursor: typical 1-20 ppm. Ion trap fragment: 0.1-0.6 Da.\n"
    "   Values like 100 ppm or 1000 ppm for precursor are almost certainly wrong.\n"
    "   If PrecursorMassTolerance looks wrong (e.g. >50 ppm for a modern instrument), set it to \"not available\".\n"
    "6. FactorValue fields mirror Characteristics only if that field is the experimental variable.\n"
    "   If Characteristics[Treatment] is \"not available\", FactorValue[Treatment] must also be.\n"
    "7. Comment[IonizationType]: only set to \"electrospray ionization\" if text confirms LC-MS.\n"
    "8. Characteristics[Disease]: if the study compares disease vs. healthy/normal, make sure\n"
    "   both the disease term AND \"normal\" are preserved (use \" | \" separator if needed).\n\n"
    "ABSTRACT CONTEXT:\n"
    "{abstract_snippet}\n\n"
    "EXTRACTED VALUES (only non-\"not available\" fields shown):\n"
    "{extracted_json}\n\n"
    "Return JSON with ONLY these two keys (empty dict/list if no corrections needed):\n"
    "  corrections : dict of field_name -> corrected_value\n"
    "  set_to_na   : list of field names to set to \"not available\"\n"
)
print("JUDGE_TEMPLATE defined.")


# ─────────────────────────────────────────────────────────────────────────

COLUMN_GROUPS: Dict[str, Dict] = {
    # -- BIOLOGY GROUPS (from ABSTRACT / INTRO / TITLE) ----------------------
    "bio.organism": {
        "columns": ["Characteristics[Organism]", "Characteristics[OrganismPart]",
                    "Characteristics[Strain]", "Characteristics[MaterialType]",
                    "Characteristics[Specimen]"],
        "sections": ["TITLE", "ABSTRACT", "INTRO"],
        "priority": 1, "skip_flag": None,
    },
    "bio.disease": {
        "columns": ["Characteristics[Disease]", "Characteristics[AnatomicSiteTumor]",
                    "Characteristics[OriginSiteDisease]", "FactorValue[Disease]"],
        "sections": ["TITLE", "ABSTRACT", "INTRO"],
        "priority": 1, "skip_flag": None,
    },
    "bio.cell": {
        "columns": ["Characteristics[CellType]", "Characteristics[CellLine]",
                    "Characteristics[CellPart]", "FactorValue[CellPart]"],
        "sections": ["ABSTRACT", "INTRO", "METHODS"],
        "priority": 1, "skip_flag": None,
    },
    "bio.subject": {
        "columns": ["Characteristics[Sex]", "Characteristics[Age]",
                    "Characteristics[AncestryCategory]", "Characteristics[BMI]",
                    "Characteristics[DevelopmentalStage]"],
        "sections": ["ABSTRACT", "METHODS"],
        "priority": 2, "skip_flag": None,
    },
    "bio.genetics": {
        "columns": ["Characteristics[Genotype]", "Characteristics[GeneticModification]",
                    "FactorValue[GeneticModification]"],
        "sections": ["ABSTRACT", "INTRO", "METHODS"],
        "priority": 3, "skip_flag": "has_genetic_modification",
    },
    "bio.treatment": {
        "columns": ["Characteristics[Treatment]", "Characteristics[Compound]",
                    "Characteristics[ConcentrationOfCompound]", "Characteristics[DiseaseTreatment]",
                    "Characteristics[Time]", "Characteristics[Temperature]",
                    "FactorValue[Treatment]", "FactorValue[Compound]",
                    "FactorValue[ConcentrationOfCompound].1", "FactorValue[Temperature]"],
        "sections": ["ABSTRACT", "METHODS", "RESULTS"],
        "priority": 3, "skip_flag": "has_compound_treatment",
    },
    "bio.tumor": {
        "columns": ["Characteristics[TumorStage]", "Characteristics[TumorGrade]",
                    "Characteristics[TumorSite]", "Characteristics[TumorSize]",
                    "Characteristics[TumorCellularity]"],
        "sections": ["ABSTRACT", "METHODS", "RESULTS"],
        "priority": 3, "skip_flag": "is_cancer_study",
    },
    "bio.experiment": {
        "columns": ["Characteristics[NumberOfBiologicalReplicates]",
                    "Characteristics[NumberOfTechnicalReplicates]",
                    "Characteristics[NumberOfSamples]",
                    "Characteristics[PooledSample]", "Characteristics[SyntheticPeptide]"],
        "sections": ["ABSTRACT", "METHODS"],
        "priority": 2, "skip_flag": None,
    },
    "bio.misc": {
        "columns": ["Characteristics[Bait]", "Characteristics[SamplingTime]",
                    "Characteristics[Depletion]", "Characteristics[SpikedCompound]",
                    "Characteristics[GrowthRate]", "Characteristics[Staining]",
                    "FactorValue[Bait]"],
        "sections": ["ABSTRACT", "METHODS"],
        "priority": 3, "skip_flag": "has_bait_protein",
    },
    # -- TECHNICAL GROUPS (from METHODS only) --------------------------------
    "tech.sample_prep": {
        "columns": ["Characteristics[ReductionReagent]", "Characteristics[AlkylationReagent]",
                    "Characteristics[CleavageAgent]", "Characteristics[Label]"],
        "sections": ["METHODS"],
        "priority": 1, "skip_flag": None,
    },
    "tech.modifications": {
        "columns": ["Characteristics[Modification]",
                    "Characteristics[Modification].1", "Characteristics[Modification].2",
                    "Characteristics[Modification].3", "Characteristics[Modification].4",
                    "Characteristics[Modification].5", "Characteristics[Modification].6"],
        "sections": ["METHODS"],
        "priority": 1, "skip_flag": None,
    },
    "tech.instrument": {
        "columns": ["Comment[Instrument]", "Comment[AcquisitionMethod]",
                    "Comment[FragmentationMethod]", "Comment[MS2MassAnalyzer]",
                    "Comment[IonizationType]"],
        "sections": ["METHODS"],
        "priority": 1, "skip_flag": None,
    },
    "tech.search": {
        "columns": ["Comment[PrecursorMassTolerance]", "Comment[FragmentMassTolerance]",
                    "Comment[NumberOfMissedCleavages]", "Comment[CollisionEnergy]"],
        "sections": ["METHODS"],
        "priority": 1, "skip_flag": None,
    },
    "tech.lc": {
        "columns": ["Comment[Separation]", "Comment[FractionationMethod]",
                    "Comment[NumberOfFractions]", "Comment[FlowRateChromatogram]",
                    "Comment[GradientTime]", "Comment[EnrichmentMethod]",
                    "FactorValue[FractionIdentifier]"],
        "sections": ["METHODS"],
        "priority": 1, "skip_flag": None,
    },
}
print(f"Defined {len(COLUMN_GROUPS)} column groups.")


# ─────────────────────────────────────────────────────────────────────────

# -- Built-in schema blocks (used when schema file is not available) ----------

GROUP_SCHEMAS: Dict[str, str] = {}

GROUP_SCHEMAS["bio.organism"] = """Characteristics[Organism]
  Meaning : Source organism of the sample
  Format  : Scientific binomial name (Genus species)
  Examples: Homo sapiens | Mus musculus | Rattus norvegicus | Saccharomyces cerevisiae
            Arabidopsis thaliana | Danio rerio | Escherichia coli | Plasmodium falciparum

Characteristics[OrganismPart]
  Meaning : Tissue or anatomical structure the sample was derived from
  Format  : Free text (tissue or organ name)
  Examples: liver | brain | kidney | lung | heart | blood plasma | blood serum | urine
            colon | prostate | ovary | testis | pancreas | muscle | spinal cord | retina
            adrenal gland | cerebellum | hippocampus | frontal cortex | amygdala

Characteristics[Strain]
  Meaning : Organism strain or breed
  Format  : Free text
  Examples: C57BL/6 | Wistar | Sprague Dawley | FVB/N | not available

Characteristics[MaterialType]
  Meaning : Broad material type of the sample
  Format  : Free text
  Examples: tissue | plasma | cell lysate | whole cell | urine | FFPE tissue | serum

Characteristics[Specimen]
  Meaning : Specific specimen type collected
  Format  : Free text
  Examples: biopsy | plasma | serum | saliva | urine | FFPE | fresh frozen tissue"""

GROUP_SCHEMAS["bio.disease"] = """Characteristics[Disease]
  Meaning : Disease state or condition of the sample source
  Format  : Free text or EFO term; "not available" for healthy/control samples
  Examples: Alzheimer's disease | Parkinson's disease | glioblastoma | breast cancer
            colorectal cancer | multiple myeloma | melanoma | hepatocellular carcinoma
            Crohn's disease | type 2 diabetes | not available
  Note    : Use "not available" for healthy/disease-free controls

Characteristics[AnatomicSiteTumor]
  Meaning : Primary anatomical site of the tumor
  Format  : Free text
  Examples: liver | lung | colon | breast | prostate | pancreas | brain | cervix

Characteristics[OriginSiteDisease]
  Meaning : Primary site of disease origin (for metastatic/disseminated disease)
  Format  : Free text
  Examples: pancreas | liver | lung | colon | not available

FactorValue[Disease]
  Meaning : Disease as the primary experimental variable (only if disease status is being compared)
  Format  : Same as Characteristics[Disease]
  Examples: not available | Alzheimer's disease | normal | not available"""

GROUP_SCHEMAS["bio.cell"] = """Characteristics[CellType]
  Meaning : Type of cells in the sample
  Format  : Free text (cell type name)
  Examples: hepatocyte | T cell | B cell | macrophage | monocyte | neutrophil
            endothelial cell | fibroblast | neuron | astrocyte | epithelial cell
            CD4+ T cell | CD8+ T cell | natural killer cell | not available

Characteristics[CellLine]
  Meaning : Name of the cell line used
  Format  : Free text (standardized cell line name)
  Examples: HeLa | HEK293 | MCF-7 | A549 | Jurkat | U87 | PC-3 | Caco-2 | not available

Characteristics[CellPart]
  Meaning : Cellular compartment or subcellular fraction
  Format  : Free text
  Examples: nucleus | cytoplasm | mitochondria | membrane | cytosol | not available

FactorValue[CellPart]
  Meaning : Cellular compartment as the experimental variable
  Format  : Same as Characteristics[CellPart]
  Examples: nucleus | cytoplasm | not available"""

GROUP_SCHEMAS["bio.subject"] = """Characteristics[Sex]
  Meaning : Biological sex of the sample source
  Format  : Controlled: male | female | mixed | not available
  Examples: male | female | mixed

Characteristics[Age]
  Meaning : Age of the subject at time of sampling
  Format  : Elapsed-time format -- REQUIRED: NNY or NNY-NNY (year), NNM (month), NNW (week)
  Examples: 40Y | 65Y | 40Y-85Y | 8W | 6M | not available
  IMPORTANT: Convert "40 years old" → "40Y"; "40-85 years" → "40Y-85Y"; "8 weeks" → "8W"

Characteristics[AncestryCategory]
  Meaning : Ancestry or ethnic background of subjects
  Format  : Free text
  Examples: European ancestry | Caucasian | Asian | African American | Hispanic | not available

Characteristics[BMI]
  Meaning : Body mass index of subjects
  Format  : Numeric value (decimal OK)
  Examples: 27.3 | 22.1-35.4 | not available

Characteristics[DevelopmentalStage]
  Meaning : Developmental or life stage of the sample source
  Format  : Free text
  Examples: adult | Embryo | Fetus | Neonatal | Infant | Child | not available"""

GROUP_SCHEMAS["bio.genetics"] = """Characteristics[Genotype]
  Meaning : Genetic background or genotype of the organism/cells
  Format  : Free text (standard genotype notation)
  Examples: WT | wild-type | TP53-/- | BRCA1+/- | KRAS G12D | not available

Characteristics[GeneticModification]
  Meaning : Engineered or induced genetic modification applied to cells or organisms
  Format  : Free text (modification type + gene name)
  Examples: CRISPR knockout TP53 | shRNA knockdown KRAS | overexpression EGFR | not available

FactorValue[GeneticModification]
  Meaning : Genetic modification as the primary experimental variable
  Format  : Same as Characteristics[GeneticModification]
  Examples: WT | TP53 knockout | not available"""

GROUP_SCHEMAS["bio.treatment"] = """Characteristics[Treatment]
  Meaning : Treatment applied to samples or subjects
  Format  : Free text
  Examples: LPS stimulation | EGF treatment | doxycycline | radiation | none | not available

Characteristics[Compound]
  Meaning : Chemical compound used in the experiment
  Format  : Free text (compound name)
  Examples: rapamycin | cisplatin | DMSO | tamoxifen | not available

Characteristics[ConcentrationOfCompound]
  Meaning : Concentration of the compound used
  Format  : Number + unit (REQUIRED)
  Examples: 10 uM | 100 nM | 5 mg/kg | 1 mM | not available

Characteristics[DiseaseTreatment]
  Meaning : Treatment status in a disease/clinical context
  Format  : Free text
  Examples: chemotherapy-naive | untreated | treated | post-surgical | not available

Characteristics[Time]
  Meaning : Time point of the experiment or sample collection
  Format  : Elapsed-time (REQUIRED: NNH for hours, NND for days)
  Examples: 6H | 24H | 48H | 7D | not available

Characteristics[Temperature]
  Meaning : Temperature condition of the experiment
  Format  : Number + unit (REQUIRED)
  Examples: 37 C | 4 C | 30 C | not available

FactorValue[Treatment]: Treatment as experimental variable -- same as Characteristics[Treatment]
FactorValue[Compound]: Compound as experimental variable -- same as Characteristics[Compound]
FactorValue[ConcentrationOfCompound].1: Concentration as variable -- same format
FactorValue[Temperature]: Temperature as variable -- same format"""

GROUP_SCHEMAS["bio.tumor"] = """Characteristics[TumorStage]
  Meaning : Tumor stage using TNM or equivalent system
  Format  : Free text
  Examples: Stage I | Stage II | Stage III | Stage IV | T2N1M0 | pT3N1 | not available

Characteristics[TumorGrade]
  Meaning : Histologic or pathologic grade of the tumor
  Format  : Free text
  Examples: Grade I | Grade II | Grade III | G1 | G2 | G3 | well-differentiated | not available

Characteristics[TumorSite]
  Meaning : Anatomical location of the primary tumor
  Format  : Free text
  Examples: liver | pancreas | colon | breast | lung | not available

Characteristics[TumorSize]
  Meaning : Measured size of the tumor
  Format  : Number + unit (REQUIRED if present)
  Examples: 2.4 cm | 15 mm | 3.1-5.0 cm | not available

Characteristics[TumorCellularity]
  Meaning : Percentage of tumor cells in the specimen
  Format  : Percentage value
  Examples: 65% | 80% | >70% | not available"""

GROUP_SCHEMAS["bio.experiment"] = """Characteristics[NumberOfBiologicalReplicates]
  Meaning : Total count of biological replicates in the study
  Format  : Integer
  Examples: 3 | 5 | 10 | not available

Characteristics[NumberOfTechnicalReplicates]
  Meaning : Total count of technical replicates
  Format  : Integer
  Examples: 2 | 3 | not available

Characteristics[NumberOfSamples]
  Meaning : Total number of samples in the study
  Format  : Integer
  Examples: 24 | 100 | 77 | not available

Characteristics[PooledSample]
  Meaning : Whether samples were pooled prior to analysis
  Format  : Controlled values only
  Examples: not pooled | pooled | not available

Characteristics[SyntheticPeptide]
  Meaning : Whether the sample consists of synthetic peptides
  Format  : Controlled values only
  Examples: synthetic | not synthetic | mixed | not available"""

GROUP_SCHEMAS["bio.misc"] = """Characteristics[Bait]
  Meaning : Bait protein in an affinity purification/pull-down experiment
  Format  : Protein or gene name
  Examples: EGFR | GFP | FLAG-tagged BRCA1 | not available

Characteristics[SamplingTime]
  Meaning : Time at which the sample was collected
  Format  : Elapsed-time or controlled label
  Examples: 0H | 24H | baseline | post-treatment | not available

Characteristics[Depletion]
  Meaning : Whether high-abundance protein depletion was applied
  Format  : Controlled values
  Examples: depleted fraction | no depletion | not available

Characteristics[SpikedCompound]
  Meaning : Internal standard spiked into the sample
  Format  : Free text
  Examples: iRT peptides | BSA | heavy-labeled peptides | not available

Characteristics[GrowthRate]
  Meaning : Cell growth rate
  Format  : Number + units
  Examples: 0.8 doublings/day | not available

Characteristics[Staining]
  Meaning : Staining applied to the sample or cells
  Format  : Free text
  Examples: hematoxylin-eosin | H&E | not available

FactorValue[Bait]
  Meaning : Bait protein as experimental variable
  Format  : Same as Characteristics[Bait]"""

GROUP_SCHEMAS["tech.sample_prep"] = """Characteristics[ReductionReagent]
  Meaning : Reducing agent used in sample preparation
  Format  : Free text
  Examples: DTT | TCEP | beta-mercaptoethanol | not available

Characteristics[AlkylationReagent]
  Meaning : Alkylation reagent used in sample preparation
  Format  : Free text
  Examples: iodoacetamide | chloroacetamide | N-ethylmaleimide | not available

Characteristics[CleavageAgent]
  Meaning : Protease used for protein digestion
  Format  : NT=<enzyme name>;AC=<PSI-MS accession>
  Examples:
    NT=Trypsin;AC=MS:1001251
    NT=Lys-C;AC=MS:1001309
    NT=Asp-N;AC=MS:1001304
    NT=Glu-C;AC=MS:1001917
    NT=Chymotrypsin;AC=MS:1001306
    NT=Arg-C;AC=MS:1001303
    NT=Lys-N;AC=MS:1003093

Characteristics[Label]
  Meaning : Sample labeling method or channel
  Format  : NT=<label>;AC=<PSI-MS accession>
  Examples:
    Label-free:  NT=label free sample;AC=MS:1002038
    TMT:         NT=TMT6plex;AC=MS:1001572  |  NT=TMT10plex;AC=MS:1001983  |  NT=TMTPro;AC=MS:1003190
    iTRAQ:       NT=iTRAQ4plex;AC=MS:1001208  |  NT=iTRAQ8plex;AC=MS:1001217
    SILAC:       NT=SILAC;AC=MS:1002048
    Dimethyl:    NT=Dimethyl;AC=MS:1002178"""

GROUP_SCHEMAS["tech.modifications"] = """Characteristics[Modification] and .1 through .6 -- protein/peptide modifications

Format for EACH slot:
  NT=<name>;AC=<UNIMOD:X>;TA=<target residue(s)>;MT=<Fixed|Variable>
  Optional: PP=<Protein N-term|Any N-term|Anywhere> for positional mods

SLOT ORDER: Fixed modifications first (lower .N index), then Variable.
  e.g. Slot 0: Carbamidomethyl (Fixed), Slot 1: Oxidation (Variable)
  Exception: if a study uses Propionamide instead of Carbamidomethyl, it goes in Slot 0.

CRITICAL: Fill slots from lowest index first. Use "not available" for unused slots.
List ALL modifications described in the search parameters -- do not miss any.

Common alkylation / fixed mods (LOOK FOR THESE FIRST):
  NT=Carbamidomethyl;AC=UNIMOD:4;TA=C;MT=Fixed           (iodoacetamide alkylation -- most studies)
  NT=Propionamide;AC=UNIMOD:24;TA=C;MT=Variable          (acrylamide/propionamide alkylation -- gel-based studies)

Common variable mods:
  NT=Oxidation;AC=UNIMOD:35;TA=M;MT=Variable             (methionine oxidation -- always look for this)
  NT=Acetyl;AC=UNIMOD:1;PP=Protein N-term;MT=Variable    (protein N-terminal acetylation -- common in database search)
  NT=cyclization;AC=UNIMOD:28;PP=Any N-term;TA=Q;MT=Variable  (Gln pyroGlu cyclization)
  NT=Phospho;AC=UNIMOD:21;TA=S,T,Y;MT=Variable           (phosphorylation)
  NT=Deamidated;AC=UNIMOD:7;TA=N,Q;MT=Variable           (deamidation)
  NT=GlyGly;AC=UNIMOD:121;TA=K;MT=Variable               (ubiquitination)

Labeling mods (Fixed):
  NT=TMT6plex;AC=UNIMOD:737;TA=K;MT=Fixed                NT=TMTPro;AC=UNIMOD:2016;TA=K;MT=Fixed
  NT=iTRAQ4plex;AC=UNIMOD:214;TA=K;MT=Fixed              NT=SILAC Lys8;AC=UNIMOD:259;TA=K;MT=Variable"""

GROUP_SCHEMAS["tech.instrument"] = """Comment[Instrument]
  Meaning : Mass spectrometer model used for data acquisition
  Format  : AC=<PSI-MS accession>;NT=<instrument name>
  Examples:
    AC=MS:1001911;NT=Q Exactive          AC=MS:1002634;NT=Q Exactive Plus
    AC=MS:1002523;NT=Q Exactive HF       AC=MS:1002877;NT=Q Exactive HF-X
    AC=MS:1002416;NT=Orbitrap Fusion     AC=MS:1002732;NT=Orbitrap Fusion Lumos
    AC=MS:1003028;NT=Orbitrap Eclipse    AC=MS:1003028;NT=Orbitrap Exploris 480
    AC=MS:1003378;NT=Orbitrap Astral
    AC=MS:1001742;NT=LTQ Orbitrap Velos  AC=MS:1001910;NT=LTQ Orbitrap Elite
    AC=MS:1001876;NT=LTQ Orbitrap XL     AC=MS:1000448;NT=LTQ Orbitrap
    AC=MS:1003004;NT=timsTOF             AC=MS:1003005;NT=timsTOF Pro

Comment[AcquisitionMethod]
  Meaning : Data acquisition strategy
  Format  : Controlled vocabulary only
  Examples: data-dependent acquisition | data-independent acquisition | targeted
  Note    : DDA=data-dependent acquisition, DIA=data-independent acquisition, SRM/MRM=targeted

Comment[FragmentationMethod]
  Meaning : Ion fragmentation/dissociation method
  Format  : AC=<PSI-MS accession>;NT=<method name>
  Examples:
    AC=MS:1000422;NT=HCD    AC=MS:1000133;NT=CID
    AC=MS:1001606;NT=ETD    AC=MS:1000250;NT=ECD
    AC=MS:1002631;NT=EThcD  AC=MS:1003189;NT=UVPD

Comment[MS2MassAnalyzer]
  Meaning : Mass analyzer used for MS2 scans
  Format  : Free text
  Examples: Orbitrap | ion trap | TOF | quadrupole | not available

Comment[IonizationType]
  Meaning : Ionization method
  Format  : Free text
  Examples: electrospray ionization | MALDI | not available"""

GROUP_SCHEMAS["tech.search"] = """Comment[PrecursorMassTolerance]
  Meaning : MS1 precursor mass tolerance for database search
  Format  : Number + unit -- unit REQUIRED (ppm or Da)
  Examples: 20 ppm | 10 ppm | 0.05 Da | 5 ppm

Comment[FragmentMassTolerance]
  Meaning : MS2 fragment mass tolerance for database search
  Format  : Number + unit -- unit REQUIRED (ppm or Da)
  Examples: 0.02 Da | 0.05 Da | 20 ppm | 0.5 Da

Comment[NumberOfMissedCleavages]
  Meaning : Maximum number of missed cleavage sites allowed in the search
  Format  : Integer
  Examples: 1 | 2 | 3

Comment[CollisionEnergy]
  Meaning : Collision energy setting for fragmentation
  Format  : Number + unit
  Examples: 28 NCE | 35% | 25 NCE | 1000 eV | not available"""

GROUP_SCHEMAS["tech.lc"] = """Comment[Separation]
  Meaning : Liquid chromatography separation method
  Format  : Free text
  Examples: reversed-phase LC | nanoLC | UHPLC | RPLC | C18 | not available

Comment[FractionationMethod]
  Meaning : Offline fractionation method applied before MS analysis
  Format  : Free text (PRIDE ontology preferred)
  Examples:
    high pH RPLC   (basic/high-pH reversed-phase)
    SCX            (strong cation exchange)
    SDS-PAGE       (gel electrophoresis / GeLC)
    no fractionation
    not available

Comment[NumberOfFractions]
  Meaning : Total number of fractions analyzed by MS
  Format  : Integer (use 1 if no fractionation)
  Examples: 12 | 6 | 24 | 1 | not available

Comment[FlowRateChromatogram]
  Meaning : LC flow rate
  Format  : Number + unit (REQUIRED)
  Examples: 300 nL/min | 400 nL/min | 200 nL/min | not available

Comment[GradientTime]
  Meaning : Duration of the LC gradient
  Format  : Number + unit (REQUIRED)
  Examples: 120 min | 60 min | 90 min | not available

Comment[EnrichmentMethod]
  Meaning : Enrichment method for PTMs or specific protein classes
  Format  : Free text
  Examples: IMAC | TiO2 | phosphopeptide enrichment | antibody enrichment | not available

FactorValue[FractionIdentifier]
  Meaning : Fraction identifier as an experimental variable
  Format  : Integer or not available
  Examples: 1 | 2 | 3 | not available"""

print(f"Built-in schema blocks defined for {len(GROUP_SCHEMAS)} groups.")


# ─────────────────────────────────────────────────────────────────────────

def _load_schema_file(schema_path: Path) -> Dict[str, Dict[str, str]]:
    """Parse sdrf_column_schema_breakdown.txt → {column: {meaning, format, example}}."""
    if not schema_path.exists():
        return {}
    raw = schema_path.read_text(encoding="utf-8", errors="replace")
    for phrase in ["the paper", "The paper", "in the paper", "from the paper",
                   "paper recommends", "paper defines", "paper states", "paper allows"]:
        raw = raw.replace(phrase, "the specification")
    fields: Dict[str, Dict[str, str]] = {}
    for block in re.split(r"-{60,}", raw):
        col_m = re.search(r"COLUMN:\s*(.+)", block)
        if not col_m:
            continue
        col = col_m.group(1).strip()
        info: Dict[str, str] = {}
        for key, pat in [("meaning", r"MEANING:\s*(.+)"),
                          ("format",  r"VALUE FORMAT:\s*(.+)"),
                          ("example", r"EXAMPLE[^:\n]*:\s*(.+)"),
                          ("rule",    r"STRUCTURAL RULE:\s*(.+)")]:
            m = re.search(pat, block)
            if m:
                info[key] = m.group(1).strip()
        if info:
            fields[col] = info
    return fields


def enrich_schema_blocks(group_schemas: Dict[str, str],
                          schema_fields: Dict[str, Dict[str, str]],
                          column_groups: Dict[str, Dict]) -> Dict[str, str]:
    """Prepend schema-file info to built-in blocks for any column we found in the file."""
    if not schema_fields:
        return group_schemas
    enriched = dict(group_schemas)
    for gid, gdef in column_groups.items():
        header_lines = []
        for col in gdef["columns"]:
            info = schema_fields.get(col)
            if not info:
                continue
            line = f"[from spec] {col}: {info.get('meaning','')} | {info.get('format','')} | e.g. {info.get('example','')}"
            header_lines.append(line)
        if header_lines:
            enriched[gid] = "\n".join(header_lines) + "\n\n" + group_schemas.get(gid, "")
    return enriched


_schema_fields = _load_schema_file(SCHEMA_FILE)
GROUP_SCHEMAS = enrich_schema_blocks(GROUP_SCHEMAS, _schema_fields, COLUMN_GROUPS)
print(f"Schema file: {'loaded ' + str(len(_schema_fields)) + ' columns' if _schema_fields else 'not found -- using built-in blocks'}")


# ─────────────────────────────────────────────────────────────────────────

# -- PubText loader -----------------------------------------------------------
def load_pubtext(pxd: str, pub_map: Dict[str, Path]) -> Dict[str, str]:
    """Load PubText for a PXD from pub_map (pxd -> Path).
    Supports JSON (structured) and TXT (plain, stored under key FULLTEXT).
    pub_map can point to test OR training PubText files."""
    path = pub_map.get(pxd)
    if path is None or not path.exists():
        return {}
    if path.suffix == ".json":
        with open(path, encoding="utf-8", errors="replace") as f:
            d = json.load(f)
        d.pop("Raw Data Files", None)
        return {k: str(v).strip() for k, v in d.items() if v}
    else:
        # Plain text fallback -- treat entire file as METHODS section
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
        return {"FULLTEXT": raw} if raw else {}


# -- Sentence/paragraph-aware text chunker -----------------------------------
def chunk_text(text: str, max_chars: int = CHUNK_SIZE) -> List[str]:
    """
    Split text into chunks at paragraph boundaries (double newlines).
    If a single paragraph exceeds max_chars, split at sentence boundaries.
    Never cuts mid-sentence. Never cuts mid-paragraph if it fits.
    """
    if len(text) <= max_chars:
        return [text]

    # Split into paragraphs first
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]

    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        # Case 1: adding this paragraph still fits
        if len(current) + len(para) + 2 <= max_chars:
            current = (current + "\n\n" + para).strip() if current else para
        # Case 2: paragraph alone exceeds max_chars → split at sentence boundaries
        elif len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            sentences = re.split(r"(?<=[.!?])\s+", para)
            sent_buf = ""
            for sent in sentences:
                if len(sent_buf) + len(sent) + 1 <= max_chars:
                    sent_buf = (sent_buf + " " + sent).strip() if sent_buf else sent
                else:
                    if sent_buf:
                        chunks.append(sent_buf)
                    sent_buf = sent
            if sent_buf:
                current = sent_buf
        # Case 3: paragraph fits alone but not with current buffer → flush and start new
        else:
            if current:
                chunks.append(current)
            current = para

    if current:
        chunks.append(current)

    return chunks if chunks else [text[:max_chars]]


def get_section_text(sections: Dict[str, str], section_names: List[str]) -> str:
    """Concatenate requested sections into a single text block."""
    parts = []
    for name in section_names:
        body = sections.get(name, "").strip()
        if body:
            parts.append(f"[{name}]\n{body}")
    return "\n\n".join(parts)


def get_section_summaries(sections: Dict[str, str], max_chars: int = 400) -> str:
    """Build brief per-section summaries for the planner prompt."""
    lines = []
    for sec in ["TITLE", "ABSTRACT", "INTRO", "METHODS", "RESULTS"]:
        body = sections.get(sec, "").strip()
        if body:
            snippet = body[:max_chars].replace("\n", " ")
            lines.append(f"[{sec}] {snippet}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────

# -- BnB 4-bit quantization config -------------------------------------------
BNB_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

_model      = None
_tokenizer  = None
_loaded_path: Optional[str] = None


def load_model(model_path: str) -> None:
    """Load model with 4-bit quantization. Unloads previous model first."""
    global _model, _tokenizer, _loaded_path
    if _loaded_path == model_path:
        print(f"  [LLM] {Path(model_path).name} already loaded.")
        return
    unload_model()
    print(f"  [LLM] Loading {Path(model_path).name} (4-bit nf4, float16 compute) ...")
    _tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    _model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=BNB_CONFIG,
        device_map="auto",
        trust_remote_code=True,
    )
    _model.eval()
    _loaded_path = model_path
    if torch.cuda.is_available():
        mem = torch.cuda.memory_allocated() / 1e9
        print(f"  [LLM] Loaded. GPU memory: {mem:.1f} GB")


def unload_model() -> None:
    """Release model from memory."""
    global _model, _tokenizer, _loaded_path
    if _model is not None:
        print(f"  [LLM] Unloading {Path(_loaded_path).name} ...")
        del _model; _model = None
    if _tokenizer is not None:
        del _tokenizer; _tokenizer = None
    _loaded_path = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("  [LLM] Unloaded. GPU cache cleared.")


def _strip_think(text: str) -> str:
    """Remove DeepSeek <think>...</think> reasoning block."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_json_blob(text: str) -> Optional[str]:
    """Find first balanced { ... } JSON object in text."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i+1]
    end = text.rfind("}")
    return text[start:end+1] if end > start else None


def llm_call(prompt: str, is_deepseek: bool = False,
             max_new_tokens: Optional[int] = None) -> Dict[str, Any]:
    """
    Single-turn LLM call. Returns parsed JSON dict. Returns {} on failure (never raises).

    Thinking mode:
    - Qwen3: disabled via enable_thinking=False (extractor/judge don't benefit from reasoning).
    - DeepSeek: thinking kept ON (planner routing decisions benefit from reasoning).
      Pass max_new_tokens=4096 for planner to leave room for <think> + JSON.
    - Both: _strip_think() always called before JSON extraction.
    """
    global _model, _tokenizer, _loaded_path
    assert _model is not None, "Call load_model() first."
    n_tokens = max_new_tokens if max_new_tokens is not None else MAX_NEW_TOKENS

    is_qwen = "qwen" in (_loaded_path or "").lower()

    # System message: instruct JSON-only output and suppress thinking for Qwen3 (/no_think)
    system_msg = (
        "You are a precise metadata extraction assistant. "
        "Respond with ONLY a valid JSON object. No explanation, no markdown, no thinking."
    )
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user",   "content": prompt},
    ]

    # apply_chat_template: try enable_thinking=False for Qwen3, fall back without it.
    # Returns either a plain Tensor or a BatchEncoding -- handle both.
    def _tokenize(extra_kwargs):
        try:
            return _tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt",
                **extra_kwargs
            )
        except Exception:
            return _tokenizer(prompt, return_tensors="pt")

    if is_qwen:
        try:
            tokenized = _tokenize({"enable_thinking": False})
        except Exception:
            tokenized = _tokenize({})
    else:
        tokenized = _tokenize({})

    if isinstance(tokenized, torch.Tensor):
        input_ids = tokenized.to(_model.device)
        input_len = input_ids.shape[-1]
        gen_kwargs: Dict[str, Any] = {"input_ids": input_ids}
    else:
        tokenized = tokenized.to(_model.device)
        input_ids = tokenized["input_ids"]
        input_len = input_ids.shape[-1]
        gen_kwargs = dict(tokenized)

    with torch.no_grad():
        output_ids = _model.generate(
            **gen_kwargs,
            max_new_tokens=n_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=_tokenizer.eos_token_id,
        )

    new_ids = output_ids[0][input_len:]
    raw = _tokenizer.decode(new_ids, skip_special_tokens=True)
    # Always strip think blocks (Qwen3 and DeepSeek both produce them)
    raw = _strip_think(raw)

    blob = _extract_json_blob(raw)
    if not blob:
        print(f"    [WARN] No JSON found. Output snippet: {raw[:200]}")
        return {}

    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        # Repair common issues: trailing commas
        blob = re.sub(r",\s*([}\]])", r"\1", blob)
        try:
            return json.loads(blob)
        except json.JSONDecodeError:
            print(f"    [WARN] JSON parse failed. Blob: {blob[:200]}")
            return {}


# ─────────────────────────────────────────────────────────────────────────

def _na(v: Any) -> str:
    if v is None:
        return "not available"
    s = str(v).strip()
    if s.lower() == "not applicable":
        return "not applicable"   # preserve: spec distinguishes N/A from unknown
    return "not available" if s.lower() in {
        "", "nan", "none", "null", "not available", "n/a", "na",
        "unknown", "not found", "absent", "textspan",
    } else s


def merge_chunk_results(chunk_results: List[Dict[str, Any]],
                         group_columns: List[str]) -> Dict[str, str]:
    """
    Merge extraction results from multiple text chunks.
    Strategy:
    - For most fields: first non-"not available" value wins.
    - For Modification slots: collect ALL unique mods across chunks, fill slots in order.
    """
    _WEAK = {"not available", "not applicable"}  # both are weaker than a concrete value
    merged: Dict[str, str] = {col: "not available" for col in group_columns}

    # Separate modification columns from regular columns
    mod_cols = [c for c in group_columns if "Modification]" in c]
    reg_cols = [c for c in group_columns if c not in mod_cols]

    # Regular fields: concrete value > not applicable > not available
    # "not applicable" is a real answer (field doesn't apply) but a concrete value wins.
    for result in chunk_results:
        for col in reg_cols:
            cur = merged[col]
            if cur not in _WEAK:
                continue  # already have a concrete value
            val = _na(result.get(col))
            if val == "not available":
                continue  # no improvement
            # "not applicable" upgrades from "not available"; concrete always replaces both
            if cur == "not available" or val not in _WEAK:
                merged[col] = val

    # Modification slots: collect all unique concrete values across chunks
    all_mods: List[str] = []
    for result in chunk_results:
        for col in mod_cols:
            val = _na(result.get(col))
            if val not in _WEAK and val not in all_mods:
                all_mods.append(val)

    for i, mcol in enumerate(mod_cols):
        merged[mcol] = all_mods[i] if i < len(all_mods) else "not available"

    return merged


# ─────────────────────────────────────────────────────────────────────────

_ORGANISMS = {
    # Human
    "human": "Homo sapiens", "homo sapiens": "Homo sapiens", "h. sapiens": "Homo sapiens",
    "human being": "Homo sapiens", "hominid": "Homo sapiens",
    # Mouse
    "mouse": "Mus musculus", "mice": "Mus musculus", "mus musculus": "Mus musculus",
    "m. musculus": "Mus musculus", "murine": "Mus musculus",
    # Rat
    "rat": "Rattus norvegicus", "rattus norvegicus": "Rattus norvegicus",
    "r. norvegicus": "Rattus norvegicus",
    # Yeast / fungi
    "yeast": "Saccharomyces cerevisiae", "saccharomyces cerevisiae": "Saccharomyces cerevisiae",
    "s. cerevisiae": "Saccharomyces cerevisiae", "baker's yeast": "Saccharomyces cerevisiae",
    "schizosaccharomyces pombe": "Schizosaccharomyces pombe",
    "fission yeast": "Schizosaccharomyces pombe",
    # Cow / bovine
    "bovine": "Bos taurus", "bos taurus": "Bos taurus", "cow": "Bos taurus",
    "cattle": "Bos taurus", "b. taurus": "Bos taurus",
    # Pig
    "pig": "Sus scrofa", "sus scrofa": "Sus scrofa", "porcine": "Sus scrofa",
    "swine": "Sus scrofa", "s. scrofa": "Sus scrofa",
    # Zebrafish
    "zebrafish": "Danio rerio", "danio rerio": "Danio rerio", "d. rerio": "Danio rerio",
    # E. coli / bacteria
    "e. coli": "Escherichia coli", "ecoli": "Escherichia coli",
    "escherichia coli": "Escherichia coli", "e.coli": "Escherichia coli",
    # Arabidopsis
    "arabidopsis": "Arabidopsis thaliana", "arabidopsis thaliana": "Arabidopsis thaliana",
    "a. thaliana": "Arabidopsis thaliana", "thale cress": "Arabidopsis thaliana",
    # Drosophila
    "drosophila": "Drosophila melanogaster",
    "drosophila melanogaster": "Drosophila melanogaster",
    "fruit fly": "Drosophila melanogaster", "d. melanogaster": "Drosophila melanogaster",
    # Rice / plants
    "rice": "Oryza sativa", "oryza sativa": "Oryza sativa", "o. sativa": "Oryza sativa",
    # Malaria parasite
    "plasmodium falciparum": "Plasmodium falciparum",
    "p. falciparum": "Plasmodium falciparum", "malaria parasite": "Plasmodium falciparum",
    # Monkey
    "chlorocebus sabaeus": "Chlorocebus sabaeus",
    "african green monkey": "Chlorocebus sabaeus",
    "vervet monkey": "Chlorocebus sabaeus",
    "macaque": "Macaca mulatta", "rhesus macaque": "Macaca mulatta",
    "macaca mulatta": "Macaca mulatta",
    # Rabbit
    "rabbit": "Oryctolagus cuniculus",
    "oryctolagus cuniculus": "Oryctolagus cuniculus",
    # Chicken
    "chicken": "Gallus gallus", "gallus gallus": "Gallus gallus",
    "g. gallus": "Gallus gallus",
    # Dog / cat
    "dog": "Canis lupus familiaris", "canis lupus familiaris": "Canis lupus familiaris",
    "canine": "Canis lupus familiaris",
    "cat": "Felis catus", "felis catus": "Felis catus", "feline": "Felis catus",
    # C. elegans
    "c. elegans": "Caenorhabditis elegans",
    "caenorhabditis elegans": "Caenorhabditis elegans",
    "nematode": "Caenorhabditis elegans",
    # Xenopus
    "xenopus": "Xenopus laevis", "xenopus laevis": "Xenopus laevis",
    # Sheep
    "sheep": "Ovis aries", "ovis aries": "Ovis aries", "ovine": "Ovis aries",
    # Horse
    "horse": "Equus caballus", "equus caballus": "Equus caballus",
}

_INSTRUMENTS = {
    "ltq orbitrap velos": ("MS:1001742", "LTQ Orbitrap Velos"),
    "orbitrap velos": ("MS:1001742", "LTQ Orbitrap Velos"),
    "ltq orbitrap elite": ("MS:1001910", "LTQ Orbitrap Elite"),
    "ltq orbitrap xl": ("MS:1001876", "LTQ Orbitrap XL"),
    "ltq orbitrap": ("MS:1000448", "LTQ Orbitrap"),
    "q exactive hf-x": ("MS:1002877", "Q Exactive HF-X"),
    "q exactive hf": ("MS:1002523", "Q Exactive HF"),
    "q exactive plus": ("MS:1002634", "Q Exactive Plus"),
    "q exactive": ("MS:1001911", "Q Exactive"),
    "orbitrap fusion lumos": ("MS:1002732", "Orbitrap Fusion Lumos"),
    "orbitrap fusion": ("MS:1002416", "Orbitrap Fusion"),
    "orbitrap eclipse": ("MS:1003028", "Orbitrap Eclipse"),
    "orbitrap exploris 480": ("MS:1003028", "Orbitrap Exploris 480"),
    "orbitrap astral": ("MS:1003378", "Orbitrap Astral"),
    "timstof pro": ("MS:1003005", "timsTOF Pro"),
    "timstof": ("MS:1003004", "timsTOF"),
    "triple tof 6600": ("MS:1002532", "TripleTOF 6600"),
    "triple tof 5600": ("MS:1001535", "TripleTOF 5600"),
    "tripletof 6600": ("MS:1002532", "TripleTOF 6600"),
    "tripletof 5600": ("MS:1001535", "TripleTOF 5600"),
    "ltq": ("MS:1000447", "LTQ"),
}

_FRAGMENTATIONS = {
    "hcd": ("MS:1000422", "HCD"),
    "high-energy collisional dissociation": ("MS:1000422", "HCD"),
    "high energy collisional dissociation": ("MS:1000422", "HCD"),
    # CID: use full name so scoring NT= extraction matches solution SDRF format
    "cid": ("MS:1000133", "collision-induced dissociation"),
    "collision-induced dissociation": ("MS:1000133", "collision-induced dissociation"),
    "etd": ("MS:1001606", "ETD"),
    "electron transfer dissociation": ("MS:1001606", "ETD"),
    "ecd": ("MS:1000250", "ECD"),
    "ethcd": ("MS:1002631", "EThcD"),
    "etcid": ("MS:1002631", "EThcD"),
    "uvpd": ("MS:1003189", "UVPD"),
}

_LABELS = {
    "label free": ("MS:1002038", "label free sample"),
    "label-free": ("MS:1002038", "label free sample"),
    "lfq": ("MS:1002038", "label free sample"),
    "label free sample": ("MS:1002038", "label free sample"),
    "tmt6plex": ("MS:1001572", "TMT6plex"),
    "tmt10plex": ("MS:1001983", "TMT10plex"),
    "tmt11plex": ("MS:1003190", "TMT11plex"),
    "tmtpro": ("MS:1003190", "TMTPro"),
    "tmt16plex": ("MS:1003190", "TMTPro"),
    "itraq4plex": ("MS:1001208", "iTRAQ4plex"),
    "itraq8plex": ("MS:1001217", "iTRAQ8plex"),
    "silac": ("MS:1002048", "SILAC"),
    "dimethyl": ("MS:1002178", "Dimethyl"),
}

_CLEAVAGE = {
    "trypsin": ("MS:1001251", "Trypsin"), "lys-c": ("MS:1001309", "Lys-C"),
    "lysc": ("MS:1001309", "Lys-C"), "asp-n": ("MS:1001304", "Asp-N"),
    "aspn": ("MS:1001304", "Asp-N"), "glu-c": ("MS:1001917", "Glu-C"),
    "gluc": ("MS:1001917", "Glu-C"), "chymotrypsin": ("MS:1001306", "Chymotrypsin"),
    "arg-c": ("MS:1001303", "Arg-C"), "argc": ("MS:1001303", "Arg-C"),
    "lys-n": ("MS:1003093", "Lys-N"), "pepsin": ("MS:1001952", "Pepsin"),
    "thermolysin": ("MS:1001918", "Thermolysin"), "elastase": ("MS:1001915", "Elastase"),
    "no cleavage": ("MS:1001955", "No cleavage"),
    "unspecific cleavage": ("MS:1001956", "Unspecific cleavage"),
    "unspecific": ("MS:1001956", "Unspecific cleavage"),
}

_MODS = {
    "carbamidomethyl": ("UNIMOD:4","C","Fixed","Carbamidomethyl"),
    "carbamidomethylation": ("UNIMOD:4","C","Fixed","Carbamidomethyl"),
    "iodoacetamide": ("UNIMOD:4","C","Fixed","Carbamidomethyl"),
    "iaa": ("UNIMOD:4","C","Fixed","Carbamidomethyl"),
    "oxidation": ("UNIMOD:35","M","Variable","Oxidation"),
    "phospho": ("UNIMOD:21","S,T,Y","Variable","Phospho"),
    "phosphorylation": ("UNIMOD:21","S,T,Y","Variable","Phospho"),
    "acetyl": ("UNIMOD:1","K","Variable","Acetyl"),
    "acetylation": ("UNIMOD:1","K","Variable","Acetyl"),
    "deamidation": ("UNIMOD:7","N,Q","Variable","Deamidated"),
    "deamidated": ("UNIMOD:7","N,Q","Variable","Deamidated"),
    "methylation": ("UNIMOD:34","K,R","Variable","Methyl"),
    "methyl": ("UNIMOD:34","K,R","Variable","Methyl"),
    "dimethyl": ("UNIMOD:36","K,R","Variable","Dimethyl"),
    "trimethyl": ("UNIMOD:37","K","Variable","Trimethyl"),
    "ubiquitination": ("UNIMOD:121","K","Variable","GlyGly"),
    "glygly": ("UNIMOD:121","K","Variable","GlyGly"),
    "propionamide": ("UNIMOD:24","C","Variable","Propionamide"),
    "acrylamide": ("UNIMOD:24","C","Variable","Propionamide"),  # acrylamide adduct = propionamide
    # N-terminal modifications
    "acetylation (protein n-term)": ("UNIMOD:1","K","Variable","Acetyl"),
    "n-terminal acetylation": ("UNIMOD:1","K","Variable","Acetyl"),
    "protein n-term acetyl": ("UNIMOD:1","K","Variable","Acetyl"),
    "n-term acetyl": ("UNIMOD:1","K","Variable","Acetyl"),
    # Cyclization / pyroGlu
    "cyclization": ("UNIMOD:28","Q","Variable","cyclization"),
    "pyroglutamate": ("UNIMOD:28","Q","Variable","cyclization"),
    "pyroglu": ("UNIMOD:28","Q","Variable","cyclization"),
    "pyro-glu": ("UNIMOD:28","Q","Variable","cyclization"),
    "gln->pyroglu": ("UNIMOD:28","Q","Variable","cyclization"),
    "tmt6plex": ("UNIMOD:737","K","Fixed","TMT6plex"),
    "tmtpro": ("UNIMOD:2016","K","Fixed","TMTPro"),
    "itraq4plex": ("UNIMOD:214","K","Fixed","iTRAQ4plex"),
    "itraq8plex": ("UNIMOD:730","K","Fixed","iTRAQ8plex"),
    "silac lys8": ("UNIMOD:259","K","Variable","SILAC Lys8"),
    "silac lys+8": ("UNIMOD:259","K","Variable","SILAC Lys8"),
    "silac arg10": ("UNIMOD:267","R","Variable","SILAC Arg10"),
    "silac arg+10": ("UNIMOD:267","R","Variable","SILAC Arg10"),
}


def _lk(d: Dict, key: str) -> Optional[Tuple]:
    k = key.lower().strip()
    if k in d:
        return d[k]
    for alias, val in d.items():
        if alias in k:
            return val
    return None


_SEX_NORM = {
    "male": "male", "m": "male",
    "female": "female", "f": "female",
    "mixed": "mixed",
    "not determined": "not available",
    "unknown sex": "not available",
}

_DEVSTAGE_NORM = {
    "adult": "adult", "adults": "adult",
    "fetus": "fetus", "foetus": "fetus", "fetal": "fetus",
    "embryo": "embryo", "embryonic": "embryo",
    "neonatal": "neonatal", "newborn": "neonatal",
    "child": "child", "children": "child", "juvenile": "child",
    "infant": "infant",
    "larva": "larva", "larval": "larva",
}

_MATERIAL_NORM = {
    "cell": "cell", "cells": "cell",
    "cell line": "cell line", "cell lines": "cell line", "cultured cell": "cell line",
    "tissue": "tissue", "tissues": "tissue",
    "organism part": "organism part",
    "plasma": "plasma",
    "serum": "serum",
    "urine": "urine",
    "csf": "cerebrospinal fluid", "cerebrospinal fluid": "cerebrospinal fluid",
    "blood": "blood",
    "saliva": "saliva",
    "proteome": "tissue",   # common LLM error -- "proteome" is not a material type
}

_FRAC_METHOD_NORM = {
    # -- Longer / more specific entries MUST come before shorter ones --
    # (dict is iterated in insertion order; first substring match wins)
    "no fractionation": "not applicable",
    "isoelectric focusing": "IEF",
    "high ph reversed phase": "high pH RPLC",
    "high ph rplc": "high pH RPLC",
    "strong cation exchange": "SCX",
    "strong anion exchange": "SAX",
    "reversed-phase lc": "reversed-phase LC",
    "reversed phase": "reversed-phase LC",
    "size exclusion": "SEC",
    "basic rplc": "high pH RPLC",
    "off-gel": "OFFGEL",
    "offgel": "OFFGEL",    # must be before "gel"
    "sds-page": "SDS-PAGE",
    "sds page": "SDS-PAGE",
    "gel": "SDS-PAGE",     # short alias -- kept last to avoid matching "offgel"
    "brp": "high pH RPLC",
    "scx": "SCX",
    "sax": "SAX",
    "ief": "IEF",
    "imac": "IMAC",
    "tio2": "TiO2",
    "rplc": "reversed-phase LC",
    "sec": "SEC",
}

# PRIDE CV lookups for Comment[Separation] / Comment[FractionationMethod]
_SEPARATION_NORM = {
    "reversed-phase chromatography": "NT=Reversed-phase chromatography;AC=PRIDE:0000563",
    "reversed phase chromatography": "NT=Reversed-phase chromatography;AC=PRIDE:0000563",
    "rplc": "NT=Reversed-phase chromatography;AC=PRIDE:0000563",
    "rp-lc": "NT=Reversed-phase chromatography;AC=PRIDE:0000563",
    "reverse phase": "NT=Reversed-phase chromatography;AC=PRIDE:0000563",
    "size exclusion chromatography": "NT=Size exclusion chromatography;AC=PRIDE:0000568",
    "sec": "NT=Size exclusion chromatography;AC=PRIDE:0000568",
    "strong cation exchange": "NT=Strong cation-exchange chromatography;AC=PRIDE:0000565",
    "scx": "NT=Strong cation-exchange chromatography;AC=PRIDE:0000565",
    "strong anion exchange": "NT=Strong anion-exchange chromatography;AC=PRIDE:0000566",
    "sax": "NT=Strong anion-exchange chromatography;AC=PRIDE:0000566",
    "mixed-mode chromatography": "NT=Mixed-mode chromatography;AC=PRIDE:0000569",
    "affinity chromatography": "NT=Affinity chromatography;AC=PRIDE:0000571",
    "gel electrophoresis": "NT=1D gel electrophoresis;AC=PRIDE:0000573",
    "1d gel": "NT=1D gel electrophoresis;AC=PRIDE:0000573",
    "2d gel": "NT=2D gel electrophoresis;AC=PRIDE:0000574",
    "off-gel electrophoresis": "NT=Off-gel electrophoresis;AC=PRIDE:0000575",
    "no fractionation": "not applicable",
    "none": "not applicable",
    "not applicable": "not applicable",
}


import re as _re_mod

def _clean_mod_nt(nt_name: str) -> str:
    """Strip '(X) fixed/variable' suffix from NT names.
    'Carbamidomethyl (C) fixed' -> 'Carbamidomethyl'
    'Oxidation (M) variable' -> 'Oxidation'
    """
    # Remove trailing ' (X) fixed', ' (X) variable', ' fixed', ' variable'
    cleaned = _re_mod.sub(r'\s*\([^)]*\)\s*(fixed|variable|Fixed|Variable)?\s*$', '', nt_name, flags=_re_mod.IGNORECASE)
    cleaned = _re_mod.sub(r'\s*(fixed|variable)\s*$', '', cleaned, flags=_re_mod.IGNORECASE)
    return cleaned.strip()


def normalize_value(col: str, val: str) -> str:
    """Apply canonical ontology format to a raw LLM value."""
    # Preserve spec-mandated missingness tokens as-is
    if val == "not applicable":
        return "not applicable"
    if _na(val) == "not available":
        return "not available"

    k = val.strip().lower()

    if col == "Characteristics[Organism]":
        hit = _lk(_ORGANISMS, val)
        return hit if hit else val  # type: ignore

    if col == "Characteristics[Sex]":
        return _SEX_NORM.get(k, val.lower())

    if col == "Characteristics[DevelopmentalStage]":
        return _DEVSTAGE_NORM.get(k, val)

    if col == "Characteristics[MaterialType]":
        return _MATERIAL_NORM.get(k, val)

    if col == "Comment[FractionationMethod]":
        # Try the norm map; if not found pass through as-is
        hit = _lk(_FRAC_METHOD_NORM, val)
        return hit if hit else val

    if col == "Comment[Separation]":
        # Try PRIDE CV separation norm map
        hit = _SEPARATION_NORM.get(k)
        if hit:
            return hit
        # Fall back to substring match
        for alias, cv_val in _SEPARATION_NORM.items():
            if alias in k:
                return cv_val
        return val

    if col == "Comment[Instrument]":
        if "NT=" in val or val.startswith("AC="):
            return val
        hit = _lk(_INSTRUMENTS, val)
        return f"AC={hit[0]};NT={hit[1]}" if hit else val

    if col == "Comment[FragmentationMethod]":
        if "NT=" in val or val.startswith("AC="):
            return val
        hit = _lk(_FRAGMENTATIONS, val)
        return f"AC={hit[0]};NT={hit[1]}" if hit else val

    if col == "Characteristics[Label]":
        if "NT=" in val or val.startswith("AC="):
            return val
        hit = _lk(_LABELS, val)
        return f"NT={hit[1]};AC={hit[0]}" if hit else val

    if col == "Comment[CleavageAgent]" or col == "Characteristics[CleavageAgent]":
        if "NT=" in val:
            return val
        if k == "not applicable":
            return "not applicable"
        hit = _lk(_CLEAVAGE, val)
        return f"NT={hit[1]};AC={hit[0]}" if hit else val

    if col.startswith("Characteristics[Modification") or col.startswith("Comment[Modification"):
        if "NT=" in val:
            # Clean verbose NT= suffix from LLM-produced values like "NT=Oxidation (M) variable"
            if val.startswith("NT="):
                parts = val.split(";")
                for pi, part in enumerate(parts):
                    if part.startswith("NT="):
                        nt_raw = part[3:]
                        parts[pi] = "NT=" + _clean_mod_nt(nt_raw)
                        break
                return ";".join(parts)
            return val
        hit = _lk(_MODS, val)
        if hit:
            ac, ta, mt, nt = hit
            return f"NT={nt};AC={ac};TA={ta};MT={mt}"
        # Try cleaning and re-matching if LLM produced verbose form
        cleaned_val = _clean_mod_nt(val)
        if cleaned_val.lower() != val.lower():
            hit2 = _lk(_MODS, cleaned_val)
            if hit2:
                ac, ta, mt, nt = hit2
                return f"NT={nt};AC={ac};TA={ta};MT={mt}"
        return val

    return val


def normalize_all(values: Dict[str, str]) -> Dict[str, str]:
    return {col: normalize_value(col, val) for col, val in values.items()}


# ─────────────────────────────────────────────────────────────────────────

# -- Component 1: PLANNER (DeepSeek R1-8B) -----------------------------------
_PLAN_DEFAULTS = {
    "study_type": "other", "is_cancer_study": False, "has_compound_treatment": False,
    "has_genetic_modification": False, "has_bait_protein": False,
    "has_fractionation": False, "has_ptm_enrichment": False, "has_multiplexing": False,
    "best_bio_sections": ["ABSTRACT", "INTRO"], "skip_groups": [], "notes": "",
}


def run_planner(sections: Dict[str, str]) -> Dict[str, Any]:
    """Run DeepSeek planner on section summaries. Returns routing plan with safe defaults.
    Uses 4096 token budget so DeepSeek's <think> block doesn't crowd out the JSON output."""
    summaries = get_section_summaries(sections, max_chars=400)
    prompt = fill_template(PLANNER_TEMPLATE, section_summaries=summaries)
    result = llm_call(prompt, is_deepseek=True, max_new_tokens=4096)
    plan = dict(_PLAN_DEFAULTS)
    plan.update({k: v for k, v in result.items() if k in _PLAN_DEFAULTS})
    return plan


def should_run_group(gid: str, gdef: Dict, plan: Dict) -> bool:
    """Decide whether to run a group for this PXD based on planner output."""
    if gdef["priority"] == 1:
        return True
    if gid in plan.get("skip_groups", []):
        return False
    flag = gdef.get("skip_flag")
    if flag and gdef["priority"] == 3:
        return bool(plan.get(flag, False))
    return True  # priority 2: run unless explicitly skipped


def resolve_sections(gid: str, gdef: Dict, plan: Dict) -> List[str]:
    """Optionally override bio group sections with planner's best_bio_sections."""
    if gid.startswith("bio.") and plan.get("best_bio_sections"):
        # Merge planner suggestion with default, preserving order
        base = gdef["sections"]
        extra = [s for s in plan["best_bio_sections"] if s not in base]
        return extra + base
    return gdef["sections"]


# ─────────────────────────────────────────────────────────────────────────

# -- Component 2: EXTRACTOR (Qwen3-8B) ---------------------------------------

def run_extractor_on_chunk(group_id: str, group_columns: List[str],
                            schema_block: str, chunk: str) -> Dict[str, str]:
    """Run Qwen extractor on a single text chunk for one column group."""
    field_list = "\n".join(f'  "{c}"' for c in group_columns)
    prompt = fill_template(
        EXTRACTOR_TEMPLATE,
        schema_block=schema_block,
        section_text=chunk,
        field_list=field_list,
    )
    raw = llm_call(prompt, is_deepseek=False)
    result: Dict[str, str] = {}
    for col in group_columns:
        val = raw.get(col)
        if val is None:
            # Try short name fallback
            short_m = re.search(r"\[(.+?)\](?:\.\d+)?$", col)
            if short_m:
                val = raw.get(short_m.group(1)) or raw.get(short_m.group(0))
        result[col] = _na(val) if val is not None else "not available"
    return result


def run_extractor_for_group(group_id: str, gdef: Dict, schema_block: str,
                             sections: Dict[str, str], plan: Dict) -> Dict[str, str]:
    """
    Extract values for one column group.
    Handles multi-chunk processing: splits long sections into paragraph-safe chunks,
    runs LLM on each, then merges results.
    """
    sec_names = resolve_sections(group_id, gdef, plan)
    full_text = get_section_text(sections, sec_names)
    if not full_text.strip():
        return {col: "not available" for col in gdef["columns"]}

    chunks = chunk_text(full_text, max_chars=CHUNK_SIZE)
    chunk_results: List[Dict[str, str]] = []

    for ci, chunk in enumerate(chunks):
        if len(chunks) > 1:
            print(f"      chunk {ci+1}/{len(chunks)} ({len(chunk)} chars)", end=" ")
        result = run_extractor_on_chunk(group_id, gdef["columns"], schema_block, chunk)
        chunk_results.append(result)
        if len(chunks) > 1:
            filled = sum(1 for v in result.values() if v != "not available")
            print(f"→ {filled} filled")

    merged = merge_chunk_results(chunk_results, gdef["columns"])
    return merged


# ─────────────────────────────────────────────────────────────────────────

# -- Component 3: JUDGE (Qwen3-8B) -------------------------------------------

def run_judge(pxd_values: Dict[str, str], abstract_snippet: str) -> Dict[str, str]:
    """
    Run Qwen judge on all extracted+normalized values.
    Returns corrected values dict (only changed values differ from input).
    """
    # Only show non-NA values to reduce prompt size
    non_na = {k: v for k, v in pxd_values.items() if v != "not available"}
    extracted_json = json.dumps(non_na, indent=2)

    prompt = fill_template(
        JUDGE_TEMPLATE,
        abstract_snippet=abstract_snippet[:500],
        extracted_json=extracted_json,
    )
    result = llm_call(prompt, is_deepseek=False)

    corrected = dict(pxd_values)
    corrections = result.get("corrections", {}) or {}
    set_to_na   = result.get("set_to_na", [])  or []

    n_corr = 0
    for col, val in corrections.items():
        if col in corrected:
            corrected[col] = _na(val)
            n_corr += 1
    for col in set_to_na:
        if col in corrected:
            corrected[col] = "not available"
            n_corr += 1

    print(f"    Judge: {n_corr} correction(s) applied")
    return corrected


# ─────────────────────────────────────────────────────────────────────────

# -- Component 4: ROW BUILDER (deterministic) --------------------------------
# Builds submission rows from the SampleSubmission template.
# ID, PXD, Raw Data File, Usage are copied as-is.
# Filename patterns encode per-row metadata that the LLM cannot know.

# --- Filename regex patterns ---
# BiologicalReplicate -- primary (group 1 or group 2):
#   group(1): explicit keyword prefixes: _b / _br / _bio / _rep / _biorep / _run / _sample / _spl
#   group(2): _R<n> suffix (e.g. UPS1_R1, Rice_F1_R1, BR1)
_BIOREP_RE = re.compile(
    r"(?:_|-)(?:br?|bio(?:logical)?(?:[_-]?rep(?:licate)?)?|rep(?:licate)?|run|sample|spl)[_-]?(\d+)(?:_|-|\b|\Z)"
    r"|(?:_|-)R(\d+)(?:_|-|\.|$)",
    re.IGNORECASE,
)
# BiologicalReplicate -- last resort: optional single letter prefix + 1-2 digit number at end.
# Covers _1, _01, _A01, _S01, _C1, _02, etc. Only used when primary pattern fails.
# Max 1 letter prefix avoids chemistry names like _TiO2 (T+iO2 would need 2+ letters).
# Numbers > 99 are rejected (likely patient/sample codes, not biological replicates).
_BIOREP_LASTRESORT_RE = re.compile(
    r"(?:_|-)(?:[A-Za-z]?)(\d{1,2})$",
    re.IGNORECASE,
)
# Fraction -- primary: matches _f01, _frac1, _fraction1, _fractionated1, _FR01 (TCGA),
#            _Fx01, _Fr9, space-delimited F1, "Fraaction" typo (PXD006675), "fractionated".
#   Terminal: _ - . space word-boundary or end-of-string, so:
#     "-Fx01-run1" and "_F12F27" (range notation) are correctly extracted.
_FRAC_RE = re.compile(
    r"(?:_|-|\s)(?:fraaction|fractionated|fraction|frac|fx|fr|f)(\d+)(?:[_\-\s]|\.|\b|$)",
    re.IGNORECASE,
)

# Fraction -- range pattern: e.g. _F12F27 (extract both numbers as possible fractions)
_FRAC_RANGE_RE = re.compile(
    r"(?:_|-)(?:f|frac|fraction)(\d{1,2})[Ff](\d{1,2})(?:_|-|\.|$)",
    re.IGNORECASE,
)
# Fraction -- last resort: camelcase Fr/Frac immediately before digits at end of stem,
#            no delimiter required (e.g. ScltlMsclSet1BRPhsFr1).
_FRAC_CAMEL_RE = re.compile(
    r"(?:Fr|Frac)(\d+)$",
    re.IGNORECASE,
)
# Fraction indicator: used to guard biorep last-resort from matching fraction numbers
_FRAC_INDICATOR_RE = re.compile(
    r"(?:_f|_F|_fr|fraction|frac)(\d+)",
    re.IGNORECASE,
)
# HPP/tissue atlas filename: {Age}_{Tissue}_{FracMethod}_{Instrument}_{BioRep}_{Frac}.raw
# e.g. Adult_Adrenalgland_bRP_Velos_1_f01.raw
_ATLAS_RE = re.compile(
    r"^(Adult|Fetal|Child|Neonatal|Embryo)_([A-Za-z0-9]+)_([A-Za-z0-9]+)_([A-Za-z0-9]+)_(\d+)_f(\d+)\.",
    re.IGNORECASE,
)
# Tissue name CamelCase -> proper SDRF name (covers 27 tissues in PXD000561)
_ATLAS_TISSUE = {
    "adrenalgland": "Adrenal gland", "esophagus": "Esophagus",
    "frontalcortex": "Frontal cortex", "gallbladder": "Gallbladder",
    "gut": "Gut", "heart": "Heart", "kidney": "Kidney", "liver": "Liver",
    "lung": "Lung", "ovary": "Ovary", "pancreas": "Pancreas",
    "prostate": "Prostate", "rectum": "Rectum", "retina": "Retina",
    "spinalcord": "Spinal cord", "testis": "Testis",
    "urinarybladder": "Urinary bladder", "brain": "Brain", "colon": "Colon",
    "placenta": "Placenta",
    # immune cells (keep exact capitalization from solution SDRF)
    "bcells": "B cells", "cd4tcells": "CD4 Tcells", "cd8tcells": "CD8 Tcells",
    "monocytes": "Monocytes", "nkcells": "NK cells", "platelets": "Platelets",
}
_ATLAS_FRACMETHOD = {
    "brp": "high pH RPLC", "gel": "SDS-PAGE", "offgel": "OFFGEL",
    "sax": "SAX", "scx": "SCX",
}
_ATLAS_INSTRUMENT = {
    "velos": ("MS:1001742", "LTQ Orbitrap Velos"),
    "elite": ("MS:1001910", "LTQ Orbitrap Elite"),
    "fusion": ("MS:1002416", "Orbitrap Fusion"),
    "lumos":  ("MS:1002732", "Orbitrap Fusion Lumos"),
    "qexactive": ("MS:1001911", "Q Exactive"),
}
_ATLAS_DEVSTAGE = {
    "adult": "Adult", "fetal": "Fetus", "child": "Child",
    "neonatal": "Neonatal", "embryo": "Embryo",
}

# Columns copied verbatim from template
_TEMPLATE_LOCK = {"ID", "PXD", "Raw Data File", "Usage"}
_SUBMISSION_COLS: Optional[List[str]] = None


def get_submission_columns(template_df: pd.DataFrame) -> List[str]:
    global _SUBMISSION_COLS
    if _SUBMISSION_COLS is None:
        _SUBMISSION_COLS = list(template_df.columns)
    return _SUBMISSION_COLS


def _apply_filename_overrides(row: Dict[str, str], fname: str) -> None:
    """Decode per-row metadata from raw filename. Overwrites LLM values when found."""
    stem = fname.rsplit(".", 1)[0]  # strip extension

    # --- 1. Atlas filename pattern ---
    # NOTE: match against fname (with extension) because _ATLAS_RE requires trailing "."
    m = _ATLAS_RE.match(fname)
    if m:
        age_tok, tissue_tok, frac_tok, instr_tok, biorep_str, frac_str = m.groups()

        # OrganismPart (capitalize first letter per SDRF convention)
        tissue_key = tissue_tok.lower()
        tissue_val = _ATLAS_TISSUE.get(tissue_key, tissue_tok.capitalize())
        if "Characteristics[OrganismPart]" in row:
            row["Characteristics[OrganismPart]"] = tissue_val
        if "Characteristics[OrganismPart].1" in row:
            row["Characteristics[OrganismPart].1"] = tissue_val

        # DevelopmentalStage (always uppercase first letter)
        devstage = _ATLAS_DEVSTAGE.get(age_tok.lower())
        if devstage and "Characteristics[DevelopmentalStage]" in row:
            row["Characteristics[DevelopmentalStage]"] = devstage

        # FractionMethod
        frac_method = _ATLAS_FRACMETHOD.get(frac_tok.lower())
        if frac_method and "Comment[FractionationMethod]" in row:
            row["Comment[FractionationMethod]"] = frac_method

        # Instrument -- always override with filename-decoded value (LLM often wrong)
        instr_key = instr_tok.lower()
        instr_hit = _ATLAS_INSTRUMENT.get(instr_key)
        if instr_hit and "Comment[Instrument]" in row:
            row["Comment[Instrument]"] = f"AC={instr_hit[0]};NT={instr_hit[1]}"

        # MaterialType -- atlas samples are always "organism part"
        if "Characteristics[MaterialType]" in row:
            row["Characteristics[MaterialType]"] = "organism part"

        # Label -- atlas proteome studies are label-free
        if "Characteristics[Label]" in row:
            row["Characteristics[Label]"] = "AC=MS:1002038;NT=label free sample"

        # FragmentationMethod -- Orbitrap atlas uses HCD
        if "Comment[FragmentationMethod]" in row:
            row["Comment[FragmentationMethod]"] = "AC=MS:1000422;NT=HCD"

        # BiologicalReplicate: atlas 5th token is a global sample-sequence number,
        # NOT a per-tissue biological replicate. SDRF convention is always "1".
        if "Characteristics[BiologicalReplicate]" in row:
            row["Characteristics[BiologicalReplicate]"] = "1"

        # FractionIdentifier (strip leading zeros: f01 -> 1)
        frac_int = str(int(frac_str))
        if "Comment[FractionIdentifier]" in row:
            row["Comment[FractionIdentifier]"] = frac_int
        if "FactorValue[FractionIdentifier]" in row:
            row["FactorValue[FractionIdentifier]"] = frac_int
        return  # atlas pattern handled everything

    # --- 2. BiologicalReplicate: primary -> fallback chain ---
    # Primary: explicit keyword prefixes or _R<n> suffix
    m = _BIOREP_RE.search(stem)
    if m and "Characteristics[BiologicalReplicate]" in row:
        biorep_n = m.group(1) or m.group(2)
        if biorep_n:
            row["Characteristics[BiologicalReplicate]"] = str(int(biorep_n))
    elif "Characteristics[BiologicalReplicate]" in row:
        # Last resort: any trailing letter-prefix + 1-2 digit number
        # e.g. _1, _01, _A01, _S01, _C1, _04 -> biorep = that number
        # Limit to <=99 to avoid mapping large patient/sample IDs (e.g. _GG191) as biorep
        # Only apply if no fraction-type pattern already matched (to avoid fraction
        # numbers being misinterpreted as biological replicate numbers)
        if not _FRAC_INDICATOR_RE.search(stem):
            m2 = _BIOREP_LASTRESORT_RE.search(stem)
            if m2:
                n_int = int(m2.group(1))
                if n_int <= 99:
                    row["Characteristics[BiologicalReplicate]"] = str(n_int)

    # --- 3. FractionIdentifier: primary -> range -> camelcase fallback ---
    m = _FRAC_RE.search(stem)
    if m:
        frac_int = str(int(m.group(1)))
        if "Comment[FractionIdentifier]" in row:
            row["Comment[FractionIdentifier]"] = frac_int
        if "FactorValue[FractionIdentifier]" in row:
            row["FactorValue[FractionIdentifier]"] = frac_int
    else:
        # Range pattern: e.g. _F12F27
        m_range = _FRAC_RANGE_RE.search(stem)
        if m_range:
            # Assign both numbers as possible fractions (choose first for now)
            frac_int = str(int(m_range.group(1)))
            if "Comment[FractionIdentifier]" in row:
                row["Comment[FractionIdentifier]"] = frac_int
            if "FactorValue[FractionIdentifier]" in row:
                row["FactorValue[FractionIdentifier]"] = frac_int
        else:
            # Camelcase last resort: Fr<n> at end of stem with no preceding delimiter
            m2 = _FRAC_CAMEL_RE.search(stem)
            if m2:
                frac_int = str(int(m2.group(1)))
                if "Comment[FractionIdentifier]" in row:
                    row["Comment[FractionIdentifier]"] = frac_int
                if "FactorValue[FractionIdentifier]" in row:
                    row["FactorValue[FractionIdentifier]"] = frac_int

    # --- 4. Fragmentation method from filename (e.g. _HCD_, _CID_, _ETD_) ---
    # Only override if the LLM didn't already produce a value
    _FNAME_FRAG = {
        "hcd":   ("MS:1000422", "HCD"),
        "cid":   ("MS:1000133", "collision-induced dissociation"),
        "etd":   ("MS:1001606", "ETD"),
        "ethcd": ("MS:1002631", "EThcD"),
        "uvpd":  ("MS:1003189", "UVPD"),
    }
    if row.get("Comment[FragmentationMethod]", "Not Applicable") in ("Not Applicable", "not available"):
        frag_m = re.search(r"(?:_|-)(HCD|CID|ETD|EThcD|UVPD)(?:_|-|\.|$)", fname, re.IGNORECASE)
        if frag_m:
            key = frag_m.group(1).lower()
            hit = _FNAME_FRAG.get(key)
            if hit and "Comment[FragmentationMethod]" in row:
                row["Comment[FragmentationMethod]"] = f"AC={hit[0]};NT={hit[1]}"


def _mod_sort_key(mod_str: str) -> int:
    """Sort key: Fixed mods (0) before Variable mods (1) before unknown (2)."""
    s = mod_str.lower()
    if "fixed" in s or ";mt=fixed" in s:
        return 0
    elif "variable" in s or ";mt=variable" in s:
        return 1
    return 2


def build_submission_rows(template_df: pd.DataFrame,
                           pxd_judged: Dict[str, Dict[str, str]]) -> pd.DataFrame:
    """
    Build the final submission DataFrame.
    Starts from SampleSubmission/training template rows.
    Fills columns from pxd_judged values, then applies per-row filename-based overrides.

    Multi-value fields: if the LLM extracted multiple distinct values separated by " | "
    (e.g. Disease: "cancer | normal"), they are distributed cyclically across rows so
    the submission contains the full unique-value set per PXD.
    """
    submission_cols = get_submission_columns(template_df)

    # Pre-index template rows by PXD to enable multi-value cycling
    pxd_row_indices: Dict[str, List[int]] = {}
    for idx, trow in template_df.iterrows():
        p = str(trow["PXD"])
        pxd_row_indices.setdefault(p, []).append(idx)
    pxd_row_counter: Dict[str, int] = {p: 0 for p in pxd_row_indices}

    rows: List[Dict[str, str]] = []

    for _, template_row in template_df.iterrows():
        pxd   = str(template_row["PXD"])
        fname = str(template_row["Raw Data File"])
        row_idx = pxd_row_counter[pxd]
        pxd_row_counter[pxd] += 1

        # Start with all columns = "Not Applicable"
        row: Dict[str, str] = {col: "Not Applicable" for col in submission_cols}
        # Copy locked columns verbatim from template
        for lock_col in _TEMPLATE_LOCK:
            if lock_col in template_row.index:
                row[lock_col] = str(template_row[lock_col])

        # Broadcast PXD-level extracted+judged values.
        # Values containing " | " are multi-value: distribute cyclically across rows
        # so the unique value set per PXD matches what was extracted.
        # Modification columns: collect all unique mods and sort Fixed before Variable.
        mod_col_vals: Dict[str, List[str]] = {}
        for col, val in pxd_judged.get(pxd, {}).items():
            if col in row and col not in _TEMPLATE_LOCK:
                if col.startswith("Characteristics[Modification") or col.startswith("Comment[Modification"):
                    # Collect all mod values for sorting later
                    if " | " in str(val):
                        parts = [v.strip() for v in str(val).split(" | ") if v.strip()]
                    else:
                        parts = [val] if val not in ("not available", "Not Applicable", "") else []
                    mod_col_vals[col] = parts
                elif " | " in str(val):
                    parts = [v.strip() for v in str(val).split(" | ") if v.strip()]
                    row[col] = parts[row_idx % len(parts)]
                else:
                    row[col] = val

        # Apply sorted modification columns (Fixed before Variable)
        if mod_col_vals:
            # Gather all unique mods across all mod columns, sort Fixed first
            all_mods: List[str] = []
            for col in sorted(mod_col_vals.keys()):
                for v in mod_col_vals[col]:
                    if v not in all_mods:
                        all_mods.append(v)
            mods_sorted = sorted(all_mods, key=_mod_sort_key)
            # Distribute sorted mods back into mod columns
            mod_cols_sorted = sorted(c for c in submission_cols
                                     if c.startswith("Characteristics[Modification")
                                     or c.startswith("Comment[Modification"))
            for i, mcol in enumerate(mod_cols_sorted):
                if mcol in row:
                    row[mcol] = mods_sorted[i] if i < len(mods_sorted) else "Not Applicable"

        # Per-row filename overrides (deterministic, highest priority)
        _apply_filename_overrides(row, fname)

        # If still no biorep found, default to "1"
        if row.get("Characteristics[BiologicalReplicate]", "Not Applicable") in ("Not Applicable", "not available"):
            if "Characteristics[BiologicalReplicate]" in row:
                row["Characteristics[BiologicalReplicate]"] = "1"

        # Spec: FractionIdentifier must start from 1 even when no fractionation.
        # FractionationMethod "Not Applicable" with no fraction detected -> "not applicable"
        frac_method = row.get("Comment[FractionationMethod]", "Not Applicable")
        frac_id     = row.get("Comment[FractionIdentifier]", "Not Applicable")
        if frac_id in ("Not Applicable", "not available"):
            if frac_method in ("Not Applicable", "not available", "not applicable", "no fractionation"):
                # No fractionation: fraction identifier = 1 (spec requirement)
                if "Comment[FractionIdentifier]" in row:
                    row["Comment[FractionIdentifier]"] = "1"
                if "FactorValue[FractionIdentifier]" in row:
                    row["FactorValue[FractionIdentifier]"] = "1"
            # else: fractionation present but number unknown -- leave as Not Applicable

        # If FractionationMethod is still Not Applicable after all overrides,
        # default to "not applicable" (88/93 training solutions use this)
        if row.get("Comment[FractionationMethod]", "Not Applicable") in ("Not Applicable", "not available"):
            if "Comment[FractionationMethod]" in row:
                row["Comment[FractionationMethod]"] = "not applicable"

        # Normalize "no fractionation" -> "not applicable"
        if row.get("Comment[FractionationMethod]") == "no fractionation":
            row["Comment[FractionationMethod]"] = "not applicable"

        rows.append(row)

    # -------------------------------------------------------------------------
    # TMT label expansion post-pass
    # For TMT experiments, the same Raw Data File appears N times (once per
    # channel). Detect TMT plex, then overwrite Characteristics[Label] and
    # Characteristics[BiologicalReplicate] so each channel gets its own label.
    # -------------------------------------------------------------------------
    _TMT_CHANNELS = {
        2:  ["TMT126", "TMT131"],
        4:  ["TMT126", "TMT127", "TMT128", "TMT129"],
        6:  ["TMT126", "TMT127", "TMT128", "TMT129", "TMT130", "TMT131"],
        8:  ["TMT126", "TMT127N", "TMT127C", "TMT128N", "TMT128C",
             "TMT129N", "TMT129C", "TMT130N"],
        10: ["TMT126", "TMT127N", "TMT127C", "TMT128N", "TMT128C",
             "TMT129N", "TMT129C", "TMT130N", "TMT130C", "TMT131"],
        11: ["TMT126", "TMT127N", "TMT127C", "TMT128N", "TMT128C",
             "TMT129N", "TMT129C", "TMT130N", "TMT130C", "TMT131N", "TMT131C"],
        16: ["TMT126", "TMT127N", "TMT127C", "TMT128N", "TMT128C",
             "TMT129N", "TMT129C", "TMT130N", "TMT130C", "TMT131N", "TMT131C",
             "TMT132N", "TMT132C", "TMT133N", "TMT133C", "TMT134N"],
        18: ["TMT126", "TMT127N", "TMT127C", "TMT128N", "TMT128C",
             "TMT129N", "TMT129C", "TMT130N", "TMT130C", "TMT131N", "TMT131C",
             "TMT132N", "TMT132C", "TMT133N", "TMT133C",
             "TMT134N", "TMT134C", "TMT135"],
    }
    _PRIDE_TMT = {
        "TMT126":  "AC=PRIDE:0000114", "TMT127":  "AC=PRIDE:0000115",
        "TMT127N": "AC=PRIDE:0000736", "TMT127C": "AC=PRIDE:0000737",
        "TMT128N": "AC=PRIDE:0000738", "TMT128C": "AC=PRIDE:0000739",
        "TMT129N": "AC=PRIDE:0000740", "TMT129C": "AC=PRIDE:0000741",
        "TMT130N": "AC=PRIDE:0000742", "TMT130C": "AC=PRIDE:0000743",
        "TMT131":  "AC=PRIDE:0000116",
        "TMT131N": "AC=PRIDE:0000744", "TMT131C": "AC=PRIDE:0000745",
        "TMT132N": "AC=PRIDE:0000746", "TMT132C": "AC=PRIDE:0000747",
        "TMT133N": "AC=PRIDE:0000748", "TMT133C": "AC=PRIDE:0000749",
        "TMT134N": "AC=PRIDE:0000750", "TMT134C": "AC=PRIDE:0000751",
        "TMT135":  "AC=PRIDE:0000752",
    }

    import re as _re_tmt
    from collections import Counter as _Counter

    def _fmt_tmt(ch):
        ac = _PRIDE_TMT.get(ch, "")
        return f"NT={ch};{ac}" if ac else f"NT={ch}"

    def _detect_tmt_plex_from_rows(pxd_rows_list, extracted_label=None):
        """Detect TMT plex from per-PXD row list (list of row dicts)."""
        # 1) Infer from how many times each file appears
        file_counts = _Counter(r["Raw Data File"] for r in pxd_rows_list)
        most_common_n = file_counts.most_common(1)[0][1] if file_counts else 1
        if most_common_n > 1 and most_common_n in _TMT_CHANNELS:
            return most_common_n
        # 2) Filename search
        for fname in file_counts:
            m = _re_tmt.search(r"TMT(\d+)", fname, _re_tmt.IGNORECASE)
            if m:
                n = int(m.group(1))
                if n in _TMT_CHANNELS:
                    return n
        # 3) Extracted label (e.g. "TMT16" or "TMT 16-plex")
        if extracted_label:
            m = _re_tmt.search(r"TMT[\s-]?(\d+)", str(extracted_label), _re_tmt.IGNORECASE)
            if m:
                n = int(m.group(1))
                if n in _TMT_CHANNELS:
                    return n
        return None

    # Group rows by PXD
    _pxd_row_map: Dict[str, List[int]] = {}
    for _ri, _row in enumerate(rows):
        _p = _row["PXD"]
        _pxd_row_map.setdefault(_p, []).append(_ri)

    for _pxd, _indices in _pxd_row_map.items():
        _pxd_rows_list = [rows[_i] for _i in _indices]

        # Check if any file repeats (sign of multiplexed experiment)
        _file_counts = _Counter(r["Raw Data File"] for r in _pxd_rows_list)
        if _file_counts.most_common(1)[0][1] <= 1:
            continue  # no file repetition -- label-free or single-channel

        # Get extracted label for this PXD (used as fallback for plex detection)
        _ext_label = pxd_judged.get(_pxd, {}).get("Characteristics[Label]", None)

        _plex = _detect_tmt_plex_from_rows(_pxd_rows_list, _ext_label)
        if _plex is None:
            continue  # cannot determine plex, leave labels as-is

        _channels = _TMT_CHANNELS[_plex]

        # For each unique file, assign TMT channels to its rows in order
        _file_to_row_indices: Dict[str, List[int]] = {}
        for _i in _indices:
            _fn = rows[_i]["Raw Data File"]
            _file_to_row_indices.setdefault(_fn, []).append(_i)

        for _fn, _row_idxs in _file_to_row_indices.items():
            for _pos, _ri in enumerate(_row_idxs):
                _ch = _channels[_pos % len(_channels)]
                if "Characteristics[Label]" in rows[_ri]:
                    rows[_ri]["Characteristics[Label]"] = _fmt_tmt(_ch)
                if "Characteristics[BiologicalReplicate]" in rows[_ri]:
                    rows[_ri]["Characteristics[BiologicalReplicate]"] = str(_pos + 1)

    return pd.DataFrame(rows, columns=submission_cols)


# ─────────────────────────────────────────────────────────────────────────

def _cache_save(pxd: str, stage: str, data: Any) -> None:
    with open(CACHE_DIR / f"{pxd}_{stage}.json", "w") as f:
        json.dump(data, f)


def _cache_load(pxd: str, stage: str) -> Optional[Any]:
    p = CACHE_DIR / f"{pxd}_{stage}.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


# ─────────────────────────────────────────────────────────────────────────

def run_pipeline(pub_map: Dict[str, Path], template_df: pd.DataFrame,
                 pxd_list: List[str]) -> Dict[str, Dict[str, str]]:
    """
    Run the full 5-component pipeline for the given PXD list.
    pub_map: dict of pxd -> PubText Path (works for both training and test files).
    Returns pxd_judged: {pxd: {column: value}} -- PXD-level extracted+judged values.
    (Row building happens separately via build_submission_rows.)
    """
    # -- Phase 1: PLANNER (DeepSeek) -----------------------------------------
    print("\n" + "="*60)
    print("Phase 1 / Planner -- DeepSeek R1-8B")
    print("="*60)
    load_model(DEEPSEEK_PATH)

    plans: Dict[str, Dict] = {}
    for pxd in pxd_list:
        cached = _cache_load(pxd, "plan")
        if cached is not None:
            plans[pxd] = cached
            print(f"  {pxd}: [cached] {cached.get('notes','')[:60]}")
            continue
        sections = load_pubtext(pxd, pub_map)
        if not sections:
            plans[pxd] = dict(_PLAN_DEFAULTS)
            print(f"  {pxd}: no text found -- using defaults")
            continue
        print(f"  {pxd}: planning...", end=" ", flush=True)
        plan = run_planner(sections)
        plans[pxd] = plan
        _cache_save(pxd, "plan", plan)
        print(f"type={plan['study_type']}  skip={plan['skip_groups']}  {plan['notes'][:60]}")

    unload_model()

    # -- Phase 2: EXTRACTOR (Qwen) --------------------------------------------
    print("\n" + "="*60)
    print("Phase 2 / Extractor -- Qwen3-8B")
    print("="*60)
    load_model(QWEN3_PATH)

    extracted: Dict[str, Dict[str, str]] = {}
    for pxd in pxd_list:
        cached = _cache_load(pxd, "extracted")
        if cached is not None:
            extracted[pxd] = cached
            n = sum(1 for v in cached.values() if v != "not available")
            print(f"  {pxd}: [cached] {n} non-NA values")
            continue

        sections = load_pubtext(pxd, pub_map)
        plan     = plans.get(pxd, dict(_PLAN_DEFAULTS))
        pxd_vals: Dict[str, str] = {}
        print(f"  {pxd}:")

        for gid, gdef in COLUMN_GROUPS.items():
            if not should_run_group(gid, gdef, plan):
                print(f"    [{gid}] skipped by planner")
                continue
            schema_block = GROUP_SCHEMAS.get(gid, "")
            print(f"    [{gid}]", end=" ", flush=True)
            result = run_extractor_for_group(gid, gdef, schema_block, sections, plan)
            pxd_vals.update(result)
            filled = sum(1 for v in result.values() if v != "not available")
            print(f"-> {filled}/{len(gdef['columns'])} fields filled")

        extracted[pxd] = pxd_vals
        _cache_save(pxd, "extracted", pxd_vals)

    # -- Phase 3: NORMALIZER (deterministic) ----------------------------------
    print("\n" + "="*60)
    print("Phase 3 / Normalizer (deterministic)")
    print("="*60)
    normalized: Dict[str, Dict[str, str]] = {}
    for pxd in pxd_list:
        normalized[pxd] = normalize_all(extracted.get(pxd, {}))
        n = sum(1 for v in normalized[pxd].values() if v != "not available")
        print(f"  {pxd}: {n} non-NA values after normalization")

    # -- Phase 4: JUDGE (Qwen, already loaded) --------------------------------
    print("\n" + "="*60)
    print("Phase 4 / Judge -- Qwen3-8B")
    print("="*60)
    pxd_judged: Dict[str, Dict[str, str]] = {}
    for pxd in pxd_list:
        cached = _cache_load(pxd, "judged")
        if cached is not None:
            cached = normalize_all(cached)  # re-normalize cached results so normalization updates always apply
            pxd_judged[pxd] = cached
            print(f"  {pxd}: [cached, re-normalized]")
            continue
        sections = load_pubtext(pxd, pub_map)
        abstract = sections.get("ABSTRACT", "")
        print(f"  {pxd}:", end=" ", flush=True)
        judged = run_judge(normalized.get(pxd, {}), abstract)
        judged = normalize_all(judged)  # re-normalize: ensures normalization updates apply even if judge output needs it
        pxd_judged[pxd] = judged
        _cache_save(pxd, "judged", judged)

    unload_model()
    return pxd_judged


# ─────────────────────────────────────────────────────────────────────────

import re as _re3

# SampleSubmission is TEST-ONLY -- its columns define the expected output format.
# Training PXDs are NOT in it; we build a blank template from training SDRF files.
template_df = pd.read_csv(SAMPLE_SUB_PATH)
sub_cols = list(template_df.columns)   # borrow column structure from SampleSubmission
print(f"SampleSubmission: {len(template_df)} rows, {len(sub_cols)} columns (test PXDs only)")

if TRAINING_MODE:
    # ------------------------------------------------------------------
    # Training mode: build blank template rows from training SDRF files.
    # Training PXDs are NOT present in SampleSubmission.csv.
    # ------------------------------------------------------------------
    assert TRAIN_SDRF_DIR and TRAIN_SDRF_DIR.exists(), \
        f"TRAIN_SDRF_DIR not found: {TRAIN_SDRF_DIR}"

    pxd_list: List[str] = []
    train_template_rows: List[Dict] = []
    row_id = 1

    for pxd in TRAIN_PXDS:
        loaded = False
        # Try Harmonized_ prefix first, then bare name; both .tsv and .csv
        for stem in (f"Harmonized_{pxd}", pxd):
            for ext in (".tsv", ".csv"):
                sdrf_path = TRAIN_SDRF_DIR / f"{stem}{ext}"
                if not sdrf_path.exists():
                    continue
                sep     = "\t" if ext == ".tsv" else ","
                sdrf_df = pd.read_csv(sdrf_path, sep=sep, dtype=str)
                pxd_list.append(pxd)
                for _, sdrf_row in sdrf_df.iterrows():
                    # Use "Raw Data File" if present, else "Source Name", else a counter
                    raw_file = (str(sdrf_row.get("Raw Data File",
                                 sdrf_row.get("Source Name", f"file_{row_id}"))).strip())
                    blank             = {c: "Not Applicable" for c in sub_cols}
                    blank["ID"]       = str(row_id)
                    blank["PXD"]      = pxd
                    blank["Raw Data File"] = raw_file
                    # Copy actual Usage from SDRF (may be "Public" or "Private")
                    blank["Usage"]    = str(sdrf_row.get("Usage", "Public")).strip() or "Public"
                    train_template_rows.append(blank)
                    row_id += 1
                loaded = True
                break
            if loaded:
                break
        if not loaded:
            print(f"  WARNING: no SDRF found for {pxd} in {TRAIN_SDRF_DIR}")

    run_df = pd.DataFrame(train_template_rows, columns=sub_cols)

    # Build pub_map for training PXDs from TRAIN_PUB_ROOT
    active_pub_map: Dict[str, pathlib.Path] = {}
    if TRAIN_PUB_ROOT and TRAIN_PUB_ROOT.exists():
        for p in safe_glob(TRAIN_PUB_ROOT, "*_PubText.json"):
            m = _re3.search(r"(PXD\d+)_PubText\.json$", p.name)
            if m and m.group(1) in pxd_list:
                active_pub_map[m.group(1)] = p
    else:
        # Fallback: test pub_json_map might have training PXDs if uploaded together
        active_pub_map = {p: pub_json_map[p] for p in pxd_list if p in pub_json_map}

    missing_pub = [p for p in pxd_list if p not in active_pub_map]
    print(f"\nTraining mode  : {len(pxd_list)} PXDs, {len(run_df)} rows")
    print(f"  SDRF template: built from training SDRF files")
    print(f"  PubText found: {len(active_pub_map)}/{len(pxd_list)}, missing: {missing_pub or 'none'}")

else:
    # ------------------------------------------------------------------
    # Test mode: use SampleSubmission filtered to current group's PXDs.
    # ------------------------------------------------------------------
    run_df         = template_df[template_df["PXD"].astype(str).isin(TEST_PXDS_GROUP)].copy().reset_index(drop=True)
    pxd_list       = TEST_PXDS_GROUP
    active_pub_map = {p: pub_json_map[p] for p in pxd_list if p in pub_json_map}
    print(f"\nTest mode (group {GROUP}): {len(pxd_list)} PXDs, {len(run_df)} rows")
    print(f"  PubText found: {len(active_pub_map)}/{len(pxd_list)}")


# ─────────────────────────────────────────────────────────────────────────

# Run the 5-component pipeline
pxd_judged = run_pipeline(active_pub_map, run_df, pxd_list)
print("\nPipeline complete.")


# ─────────────────────────────────────────────────────────────────────────

# Phase 5: ROW BUILDER -- construct submission from template rows
print("\n" + "="*60)
print("Phase 5 / Row Builder (deterministic)")
print("="*60)

if TRAINING_MODE:
    # Build partial submission for training PXDs only
    submission_df = build_submission_rows(run_df, pxd_judged)
    assert len(submission_df) == len(run_df), \
        f"Row count mismatch! Got {len(submission_df)}, expected {len(run_df)}"
else:
    # Build submission for the current group's PXDs.
    # Load SampleSubmission to get the correct row structure, filter to group PXDs.
    import pandas as _pd_sub
    _sample_full = _pd_sub.read_csv(SAMPLE_SUB_PATH)
    _submission_cols = list(_sample_full.columns)

    # Filter SampleSubmission to current group's PXDs
    _group_df = _sample_full[_sample_full["PXD"].astype(str).isin(TEST_PXDS_GROUP)].copy().reset_index(drop=True)

    # Build rows using the row builder (uses run_df which is already group-filtered)
    submission_df = build_submission_rows(run_df, pxd_judged)

    # Ensure column order matches SampleSubmission exactly
    assert list(submission_df.columns) == _submission_cols, \
        "Column mismatch with SampleSubmission.csv!"

# Verify columns match SampleSubmission
_ref_cols = list(pd.read_csv(SAMPLE_SUB_PATH).columns)
assert list(submission_df.columns) == _ref_cols, "Column mismatch with SampleSubmission.csv!"

submission_df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSubmission written -> {OUTPUT_CSV}")
print(f"  Rows   : {len(submission_df)}")
print(f"  Columns: {len(submission_df.columns)}")
if GROUP is not None and not TRAINING_MODE:
    print(f"  Group  : {GROUP} of 3 ({len(TEST_PXDS_GROUP)} PXDs)")
print(submission_df[["PXD", "Raw Data File", "Characteristics[Organism]",
                      "Characteristics[Disease]", "Characteristics[Label]",
                      "Comment[Instrument]"]].head(5))


# ─────────────────────────────────────────────────────────────────────────

if not TRAINING_MODE:
    print("Test mode -- skipping evaluation. Submission is at:", OUTPUT_CSV)
else:
    # Load scoring function
    import importlib.util, sys as _sys
    assert SCORING_PY_PATH and SCORING_PY_PATH.exists(),         f"Scoring.py not found under {KAGGLE_INPUT}. Upload it as a Kaggle dataset."
    _spec = importlib.util.spec_from_file_location("Scoring", SCORING_PY_PATH)
    _mod  = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    score_fn = _mod.score
    print(f"Scoring.py loaded from {SCORING_PY_PATH}")

    # Build solution DataFrame from harmonized SDRF files
    solution_parts = []
    for pxd in TRAIN_PXDS:
        found = False
        for stem in (f"Harmonized_{pxd}", pxd):
            for ext in (".tsv", ".csv"):
                p = TRAIN_SDRF_DIR / f"{stem}{ext}"
                if p.exists():
                    sep = "\t" if ext == ".tsv" else ","
                    df = pd.read_csv(p, sep=sep, dtype=str)
                    df["PXD"] = pxd
                    if "ID" not in df.columns:
                        df.insert(0, "ID", range(1, len(df)+1))
                    solution_parts.append(df)
                    found = True
                    break
            if found:
                break
        if not found:
            print(f"  WARNING: No harmonized SDRF found for {pxd} in {TRAIN_SDRF_DIR}")

    if not solution_parts:
        print("No solution files found -- cannot score.")
    else:
        solution_df = pd.concat(solution_parts, ignore_index=True)
        print(f"\nSolution : {len(solution_df)} rows, {solution_df['PXD'].nunique()} PXDs")
        print(f"Submission: {len(submission_df)} rows, {submission_df['PXD'].nunique()} PXDs")

        eval_df, final_score = score_fn(solution_df.copy(), submission_df.copy(), "ID")

        print("\n" + "="*60)
        print(f"  FINAL F1 SCORE: {final_score:.4f}")
        print("="*60)
        print("\nPer-column breakdown (top 20 by F1):")
        print(eval_df.sort_values("f1", ascending=False)
                     [["pxd", "AnnotationType", "precision", "recall", "f1"]]
                     .head(20).to_string(index=False))

        eval_df.to_csv(OUTPUT_DIR / "eval_metrics.csv", index=False)
        print(f"\nDetailed metrics saved → {OUTPUT_DIR / 'eval_metrics.csv'}")
