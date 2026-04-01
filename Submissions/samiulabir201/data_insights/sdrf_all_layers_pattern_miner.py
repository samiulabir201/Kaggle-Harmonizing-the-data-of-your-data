#!/usr/bin/env python3
"""
Deterministic SDRF extractor with explicit LLM handoff flags.

Purpose
-------
This script does exactly two things:

1. Extract fields that can be handled cleanly with deterministic methods:
   - parsing
   - exact / weighted text matching
   - normalization
   - ontology mapping
   - bounded structural rules for a small safe subset

2. Mark every remaining field as unresolved for later LLM handling.
   It does NOT guess, hallucinate, or fill uncertain values.

Design principle
----------------
Be conservative. Precision over recall.
Only fill a field when there is direct evidence or a trusted deterministic rule.
Everything else is surfaced explicitly for downstream LLM processing.

Inputs
------
- Competition zip containing training/test PubText and sample submission
- For test mode: SampleSubmission.csv + Test PubText
- For train mode: Training PubText + Harmonized SDRFs (optional diagnostics)

Outputs
-------
- deterministic_submission.csv        (for test mode)
- deterministic_rows.tsv             (full row-level output with filled values)
- llm_todo.tsv                       (all unresolved fields for downstream LLM)
- extraction_summary.json            (coverage stats)

Usage examples
--------------
Test / submission mode:
python sdrf_deterministic_extract_then_flag_llm.py \
  --zip "C:/path/to/harmonizing-the-data-of-your-data.zip" \
  --mode test \
  --out "C:/path/to/out"

Training diagnostics mode:
python sdrf_deterministic_extract_then_flag_llm.py \
  --zip "C:/path/to/harmonizing-the-data-of-your-data.zip" \
  --mode train \
  --out "C:/path/to/out"
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


# =============================================================================
# 0. General utilities
# =============================================================================

def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def norm_text(s: str) -> str:
    s = s.lower()
    s = s.replace("’", "'").replace("`", "'")
    s = re.sub(r"[\t\r\n]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    s = str(v).strip()
    return s == "" or s.lower() in {"nan", "none", "null"}


def is_na_like(v: Any) -> bool:
    if is_missing(v):
        return True
    s = str(v).strip().lower()
    return s in {"not applicable", "n/a", "na", "unknown", "none", "null"}


def parse_csv_bytes(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(pd.io.common.BytesIO(raw))


def read_zip_text(zf: zipfile.ZipFile, member: str) -> str:
    return zf.read(member).decode("utf-8", errors="replace")


def parse_json_text(text: str) -> Dict[str, Any]:
    return json.loads(text)


def unique_non_na(values: Iterable[Any]) -> List[str]:
    out: List[str] = []
    seen = set()
    for v in values:
        if is_na_like(v):
            continue
        s = str(v).strip()
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def best_match_section(matches: List[Tuple[str, float, str]]) -> Tuple[Optional[str], Optional[float], Optional[str]]:
    if not matches:
        return None, None, None
    matches = sorted(matches, key=lambda x: (-x[1], x[0]))
    return matches[0]


# =============================================================================
# 1. Submission schema
# =============================================================================

SUBMISSION_COLUMNS = [
    "ID", "PXD", "Raw Data File",
    "Characteristics[Age]",
    "Characteristics[AlkylationReagent]",
    "Characteristics[AnatomicSiteTumor]",
    "Characteristics[AncestryCategory]",
    "Characteristics[BMI]",
    "Characteristics[Bait]",
    "Characteristics[BiologicalReplicate]",
    "Characteristics[CellLine]",
    "Characteristics[CellPart]",
    "Characteristics[CellType]",
    "Characteristics[CleavageAgent]",
    "Characteristics[Compound]",
    "Characteristics[ConcentrationOfCompound]",
    "Characteristics[Depletion]",
    "Characteristics[DevelopmentalStage]",
    "Characteristics[DiseaseTreatment]",
    "Characteristics[Disease]",
    "Characteristics[GeneticModification]",
    "Characteristics[Genotype]",
    "Characteristics[GrowthRate]",
    "Characteristics[Label]",
    "Characteristics[MaterialType]",
    "Characteristics[Modification]",
    "Characteristics[Modification].1",
    "Characteristics[Modification].2",
    "Characteristics[Modification].3",
    "Characteristics[Modification].4",
    "Characteristics[Modification].5",
    "Characteristics[Modification].6",
    "Characteristics[NumberOfBiologicalReplicates]",
    "Characteristics[NumberOfSamples]",
    "Characteristics[NumberOfTechnicalReplicates]",
    "Characteristics[OrganismPart]",
    "Characteristics[Organism]",
    "Characteristics[OriginSiteDisease]",
    "Characteristics[PooledSample]",
    "Characteristics[ReductionReagent]",
    "Characteristics[SamplingTime]",
    "Characteristics[Sex]",
    "Characteristics[Specimen]",
    "Characteristics[SpikedCompound]",
    "Characteristics[Staining]",
    "Characteristics[Strain]",
    "Characteristics[SyntheticPeptide]",
    "Characteristics[Temperature]",
    "Characteristics[Time]",
    "Characteristics[Treatment]",
    "Characteristics[TumorCellularity]",
    "Characteristics[TumorGrade]",
    "Characteristics[TumorSite]",
    "Characteristics[TumorSize]",
    "Characteristics[TumorStage]",
    "Comment[AcquisitionMethod]",
    "Comment[CollisionEnergy]",
    "Comment[EnrichmentMethod]",
    "Comment[FlowRateChromatogram]",
    "Comment[FractionIdentifier]",
    "Comment[FractionationMethod]",
    "Comment[FragmentMassTolerance]",
    "Comment[FragmentationMethod]",
    "Comment[GradientTime]",
    "Comment[Instrument]",
    "Comment[IonizationType]",
    "Comment[MS2MassAnalyzer]",
    "Comment[NumberOfFractions]",
    "Comment[NumberOfMissedCleavages]",
    "Comment[PrecursorMassTolerance]",
    "Comment[Separation]",
    "FactorValue[Bait]",
    "FactorValue[CellPart]",
    "FactorValue[Compound]",
    "FactorValue[ConcentrationOfCompound].1",
    "FactorValue[Disease]",
    "FactorValue[FractionIdentifier]",
    "FactorValue[GeneticModification]",
    "FactorValue[Temperature]",
    "FactorValue[Treatment]",
    "Usage",
]

# Safe deterministic fillable fields only.
# Everything else is intentionally left unresolved for LLM.
DETERMINISTIC_FIELDS = {
    # identity / filename
    "PXD",
    "Raw Data File",
    "Characteristics[BiologicalReplicate]",
    "Comment[FractionIdentifier]",
    "FactorValue[FractionIdentifier]",

    # robust text / normalization fields
    "Characteristics[Organism]",
    "Characteristics[OrganismPart]",
    "Characteristics[CellType]",
    "Characteristics[Strain]",
    "Characteristics[Disease]",
    "Characteristics[ReductionReagent]",
    "Characteristics[AlkylationReagent]",
    "Characteristics[CleavageAgent]",
    "Characteristics[SyntheticPeptide]",
    "Characteristics[Temperature]",
    "Characteristics[Time]",
    "Characteristics[Treatment]",
    "Characteristics[Depletion]",
    "Characteristics[DevelopmentalStage]",
    "Characteristics[AncestryCategory]",
    "Characteristics[Sex]",
    "Characteristics[MaterialType]",

    # safe bounded structural / ontology fields
    "Characteristics[Label]",
    "Characteristics[Modification]",
    "Characteristics[Modification].1",
    "Characteristics[Modification].2",
    "Characteristics[Modification].3",
    "Comment[AcquisitionMethod]",
    "Comment[CollisionEnergy]",
    "Comment[EnrichmentMethod]",
    "Comment[FragmentMassTolerance]",
    "Comment[FragmentationMethod]",
    "Comment[Instrument]",
    "Comment[IonizationType]",
    "Comment[MS2MassAnalyzer]",
    "Comment[NumberOfMissedCleavages]",
    "Comment[PrecursorMassTolerance]",
    "Comment[Separation]",
    "Comment[FractionationMethod]",

    # safe factor values from filename/text
    "FactorValue[Temperature]",
    "FactorValue[Treatment]",
}


# =============================================================================
# 2. Canonical vocabularies and deterministic normalizers
# =============================================================================

SECTION_WEIGHTS = {
    "METHODS": 1.00,
    "RESULTS": 0.70,
    "ABSTRACT": 0.55,
    "TITLE": 0.45,
    "INTRO": 0.35,
    "DISCUSS": 0.20,
    "FIG": 0.20,
    "TXT": 0.10,
}

COMMON_ORGANISMS = {
    "human": "Homo sapiens",
    "homo sapiens": "Homo sapiens",
    "mouse": "Mus musculus",
    "mice": "Mus musculus",
    "mus musculus": "Mus musculus",
    "rat": "Rattus norvegicus",
    "rattus norvegicus": "Rattus norvegicus",
    "yeast": "Saccharomyces cerevisiae",
    "saccharomyces cerevisiae": "Saccharomyces cerevisiae",
    "bovine": "Bos taurus",
    "bos taurus": "Bos taurus",
    "cow": "Bos taurus",
    "pig": "Sus scrofa",
    "sus scrofa": "Sus scrofa",
    "zebrafish": "Danio rerio",
    "danio rerio": "Danio rerio",
    "e. coli": "Escherichia coli",
    "escherichia coli": "Escherichia coli",
    "arabidopsis": "Arabidopsis thaliana",
    "arabidopsis thaliana": "Arabidopsis thaliana",
    "drosophila": "Drosophila melanogaster",
    "drosophila melanogaster": "Drosophila melanogaster",
    "chlorocebus sabaeus": "Chlorocebus sabaeus",
    "african green monkey": "Chlorocebus sabaeus",
    "vero e6": "Chlorocebus sabaeus",
}

INSTRUMENT_ACCESSIONS = {
    "ltq orbitrap": "MS:1000448",
    "ltq orbitrap xl": "MS:1001876",
    "ltq orbitrap velos": "MS:1001742",
    "orbitrap velos": "MS:1001742",
    "ltq orbitrap elite": "MS:1001910",
    "q exactive": "MS:1001911",
    "q exactive plus": "MS:1002634",
    "q exactive hf": "MS:1002523",
    "q exactive hf-x": "MS:1002877",
    "orbitrap fusion": "MS:1002416",
    "orbitrap fusion lumos": "MS:1002732",
    "orbitrap exploris 480": "MS:1003028",
    "orbitrap astral": "MS:1003378",
    "timstof": "MS:1003004",
    "timstof pro": "MS:1003005",
    "tripletof 5600": "MS:1001535",
    "tripletof 6600": "MS:1002532",
    "ltq": "MS:1000447",
}

FRAGMENTATION_ACCESSIONS = {
    "hcd": "MS:1000422",
    "high-energy collisional dissociation": "MS:1000422",
    "cid": "MS:1000133",
    "collision-induced dissociation": "MS:1000133",
    "etd": "MS:1001606",
    "electron transfer dissociation": "MS:1001606",
    "ecd": "MS:1000250",
    "electron capture dissociation": "MS:1000250",
    "ethcd": "MS:1002631",
    "etcid": "MS:1002631",
    "uvpd": "MS:1003189",
}

CLEAVAGE_AGENT_ACCESSIONS = {
    "trypsin": "MS:1001251",
    "lys-c": "MS:1001309",
    "lys c": "MS:1001309",
    "asp-n": "MS:1001304",
    "glu-c": "MS:1001917",
    "chymotrypsin": "MS:1001306",
    "arg-c": "MS:1001303",
    "unspecific cleavage": "MS:1001956",
}

LABEL_ACCESSIONS = {
    "label free": "MS:1002038",
    "label-free": "MS:1002038",
    "label free sample": "MS:1002038",
    "lfq": "MS:1002038",
    "tmt6plex": "MS:1001572",
    "tmt10plex": "MS:1001983",
    "tmt11plex": "MS:1003190",
    "tmtpro": "MS:1003190",
    "itraq4plex": "MS:1001208",
    "itraq8plex": "MS:1001217",
    "silac": "MS:1002048",
}

MODIFICATION_UNIMOD = {
    "carbamidomethyl": {"ac": "UNIMOD:4", "ta": "C", "mt": "Fixed"},
    "oxidation": {"ac": "UNIMOD:35", "ta": "M", "mt": "Variable"},
    "phospho": {"ac": "UNIMOD:21", "ta": "S,T,Y", "mt": "Variable"},
    "phosphorylation": {"ac": "UNIMOD:21", "ta": "S,T,Y", "mt": "Variable"},
    "acetyl": {"ac": "UNIMOD:1", "ta": "K", "mt": "Variable", "pp": "Any N-term"},
    "deamidation": {"ac": "UNIMOD:7", "ta": "N,Q", "mt": "Variable"},
    "deamidated": {"ac": "UNIMOD:7", "ta": "N,Q", "mt": "Variable"},
    "glygly": {"ac": "UNIMOD:121", "ta": "K", "mt": "Variable"},
    "digly": {"ac": "UNIMOD:121", "ta": "K", "mt": "Variable"},
    "propionamide": {"ac": "UNIMOD:24", "ta": "C", "mt": "Variable"},
    "tmt6plex": {"ac": "UNIMOD:737", "ta": "K", "mt": "Fixed", "pp": "Any N-term"},
    "tmtpro": {"ac": "UNIMOD:2016", "ta": "K", "mt": "Fixed", "pp": "Any N-term"},
    "itraq4plex": {"ac": "UNIMOD:214", "ta": "K", "mt": "Fixed", "pp": "Any N-term"},
    "itraq8plex": {"ac": "UNIMOD:730", "ta": "K", "mt": "Fixed", "pp": "Any N-term"},
}

REDUCTION_REAGENTS = {
    "dtt": "DTT",
    "dithiothreitol": "DTT",
    "tcep": "TCEP",
    "beta-mercaptoethanol": "beta-mercaptoethanol",
    "2-mercaptoethanol": "beta-mercaptoethanol",
    "bme": "beta-mercaptoethanol",
}

ALKYLATION_REAGENTS = {
    "iodoacetamide": "iodoacetamide",
    "iaa": "iodoacetamide",
    "chloroacetamide": "chloroacetamide",
    "caa": "chloroacetamide",
    "n-ethylmaleimide": "N-ethylmaleimide",
    "nem": "N-ethylmaleimide",
    "propionamide": "propionamide",
}

MS2_ANALYZER_ACCESSIONS = {
    "orbitrap": "MS:1000484",
    "ion trap": "MS:1000264",
    "tof": "MS:1000084",
    "quadrupole": "MS:1000081",
}

MOD_SCAN_PATTERNS = [
    (re.compile(r"\bpropionamide\b", re.IGNORECASE), "NT=propionamide;AC=UNIMOD:24;TA=C;MT=Variable"),
    (re.compile(r"\bcarbamidomethyl", re.IGNORECASE), "NT=Carbamidomethyl;AC=UNIMOD:4;TA=C;MT=Fixed"),
    (re.compile(r"\boxidation\b", re.IGNORECASE), "NT=Oxidation;AC=UNIMOD:35;TA=M;MT=Variable"),
    (re.compile(r"\bphospho(?:rylation)?\b", re.IGNORECASE), "NT=Phospho;AC=UNIMOD:21;TA=S,T,Y;MT=Variable"),
    (re.compile(r"\bdeamida(?:tion|ted?)\b", re.IGNORECASE), "NT=Deamidated;AC=UNIMOD:7;TA=N,Q;MT=Variable"),
    (re.compile(r"\bacetyl(?:ation)?\b", re.IGNORECASE), "NT=Acetyl;AC=UNIMOD:1;PP=Any N-term;MT=Variable"),
    (re.compile(r"\bglygly\b|\bdigly\b", re.IGNORECASE), "NT=GlyGly;AC=UNIMOD:121;TA=K;MT=Variable"),
]

FRACTIONATION_PATTERNS = [
    (re.compile(r"\bscx\b|strong\s+cation\s+exchange", re.IGNORECASE), "NT=SCX;AC=PRIDE:0000555"),
    (re.compile(r"\bsax\b|strong\s+anion\s+exchange", re.IGNORECASE), "NT=SAX;AC=PRIDE:0000556"),
    (re.compile(r"high.?pH\s+(?:RPLC|reversed?.?phase|RP.?LC)|\bbRP\b|basic\s+RPLC", re.IGNORECASE), "NT=high pH RPLC;AC=PRIDE:0000564"),
    (re.compile(r"\bSDS.?PAGE\b|sodium\s+dodecyl\s+sulph?ate.{0,40}polyacrylamide", re.IGNORECASE), "NT=Sodium dodecyl sulfate polyacrylamide gel electrophoresis;AC=PRIDE:0000124"),
    (re.compile(r"no\s+fractionation|non[\s\-]fractionated|without\s+(?:any\s+)?fractionation", re.IGNORECASE), "no fractionation"),
]

ENRICHMENT_PATTERNS = [
    (re.compile(r"\bimac\b|fe\(iii\)-imac|fe3\+-imac", re.IGNORECASE), "IMAC"),
    (re.compile(r"\btio2\b", re.IGNORECASE), "TiO2"),
    (re.compile(r"phosphopeptide\s+enrichment|enrichment\s+of\s+phosphorylated", re.IGNORECASE), "phospho_enrichment"),
    (re.compile(r"\bglygly\b|\bdigly\b", re.IGNORECASE), "GlyGly_enrichment"),
]

ORGANISM_PART_PATTERNS = [
    (re.compile(r"\bbrain\b|\bcortex\b|\bhippocampus\b", re.IGNORECASE), "brain"),
    (re.compile(r"\bliver\b|\bhepatic\b", re.IGNORECASE), "liver"),
    (re.compile(r"\bkidney\b|\brenal\b", re.IGNORECASE), "kidney"),
    (re.compile(r"\blung\b", re.IGNORECASE), "lung"),
    (re.compile(r"\bheart\b|\bmyocard", re.IGNORECASE), "Heart"),
    (re.compile(r"\bcervix\b|\bcervical\b", re.IGNORECASE), "cervix"),
    (re.compile(r"\bbreast\b|\bmammary\b", re.IGNORECASE), "breast"),
    (re.compile(r"\bblood\s+plasma\b", re.IGNORECASE), "blood plasma"),
    (re.compile(r"\bblood\s+serum\b|\bserum\b", re.IGNORECASE), "blood serum"),
    (re.compile(r"\bplasma\b", re.IGNORECASE), "plasma"),
    (re.compile(r"\burine\b", re.IGNORECASE), "urine"),
    (re.compile(r"\bmilk\b|\bwhey\b", re.IGNORECASE), "milk"),
    (re.compile(r"\bmacrophages?\b|bone\s+marrow[- ]derived\s+macrophages?", re.IGNORECASE), "macrophage"),
    (re.compile(r"\bplatelets?\b", re.IGNORECASE), "platelet"),
]

DISEASE_PATTERNS = [
    (re.compile(r"\bAlzheimer'?s?\s+disease\b", re.IGNORECASE), "Alzheimer's disease"),
    (re.compile(r"\bParkinson'?s?\s+disease\b", re.IGNORECASE), "Parkinson's disease"),
    (re.compile(r"\bglioblastoma\b|\bGBM\b", re.IGNORECASE), "glioblastoma"),
    (re.compile(r"\bmultiple\s+myeloma\b", re.IGNORECASE), "multiple myeloma"),
    (re.compile(r"\bmelanoma\b", re.IGNORECASE), "melanoma"),
    (re.compile(r"\bleukemia\b", re.IGNORECASE), "leukemia"),
    (re.compile(r"\blymphoma\b", re.IGNORECASE), "lymphoma"),
    (re.compile(r"\badenocarcinoma\b", re.IGNORECASE), "adenocarcinoma"),
    (re.compile(r"\bcancer\b|\bcarcinoma\b|\btumou?r\b", re.IGNORECASE), "cancer"),
    (re.compile(r"\bhealthy\s+(?:control|donor|subject|volunteer)\b|\bnormal\s+(?:tissue|sample|control)\b", re.IGNORECASE), "normal"),
]

SEX_PATTERNS = [
    (re.compile(r"\bmale\s+(?:patients?|subjects?|volunteers?|donors?|mice|mouse|rats?)\b", re.IGNORECASE), "Male"),
    (re.compile(r"\bfemale\s+(?:patients?|subjects?|volunteers?|donors?|mice|mouse|rats?)\b", re.IGNORECASE), "Female"),
    (re.compile(r"\bmen\s+and\s+women\b|\bmale\s+and\s+female\b|\bboth\s+sex", re.IGNORECASE), "mixed"),
]

ANCESTRY_PATTERNS = [
    (re.compile(r"\bAfrican[\s\-]American\b", re.IGNORECASE), "African American"),
    (re.compile(r"\bCaucasian\b|\bEuropean\b", re.IGNORECASE), "Caucasian"),
    (re.compile(r"\bAsian\b", re.IGNORECASE), "Asian"),
    (re.compile(r"\bHispanic\b|\bLatino\b|\bLatina\b", re.IGNORECASE), "Hispanic"),
    (re.compile(r"\bBlack\b", re.IGNORECASE), "Black"),
]

DEVELOPMENTAL_STAGE_PATTERNS = [
    (re.compile(r"\bpostmortem\b|\bpost-mortem\b", re.IGNORECASE), "adult"),
    (re.compile(r"\bembryonic\b|\bembryo(?:s|\s+stage)?\b", re.IGNORECASE), "Embryo"),
    (re.compile(r"\bfetal\b|\bfoetal\b|\bfetus\b|\bfoetus\b", re.IGNORECASE), "Fetus"),
    (re.compile(r"\bneonatal\b|\bnewborn\b", re.IGNORECASE), "Neonatal"),
    (re.compile(r"\binfant\b|\btoddler\b", re.IGNORECASE), "Infant"),
    (re.compile(r"\bpediatric\b|\bpaediatric\b|\bchildren?\b", re.IGNORECASE), "Child"),
    (re.compile(r"\badult\b", re.IGNORECASE), "adult"),
]

DEPLETION_PATTERNS = [
    (re.compile(r"no\s+depletion|without\s+(?:any\s+)?depletion|undepleted", re.IGNORECASE), "no depletion"),
    (re.compile(r"depleted?\s+(?:fraction|samples?|plasma|serum)|depletion\s+of\s+(?:high.?abundance|abundant)", re.IGNORECASE), "depleted fraction"),
]

SYNTHETIC_PEPTIDE_PATTERNS = [
    re.compile(r"\bsynthetic\s+(?:tryptic\s+)?peptides?\b", re.IGNORECASE),
    re.compile(r"\bheavy.{0,10}labeled\s+synthetic\s+peptides?\b", re.IGNORECASE),
    re.compile(r"\bpeptide\s+(?:standard|library|atlas|spike.?in)\b", re.IGNORECASE),
]

PRECURSOR_TOL_PATTERNS = [
    re.compile(r"precursor\s+(?:ion\s+)?mass\s+tolerance\s+(?:of\s+|was\s+set\s+(?:to|as)\s+)?(\d+\.?\d*)\s*(ppm|Da|mDa)", re.IGNORECASE),
    re.compile(r"MS1\s+(?:mass\s+)?tolerance\s+(?:of\s+)?(\d+\.?\d*)\s*(ppm|Da)", re.IGNORECASE),
]

FRAGMENT_TOL_PATTERNS = [
    re.compile(r"fragment\s+(?:ion\s+)?mass\s+tolerance\s+(?:of\s+|was\s+set\s+(?:to|as)\s+)?(\d+\.?\d*)\s*(ppm|Da|mDa)", re.IGNORECASE),
    re.compile(r"MS2\s+(?:mass\s+)?tolerance\s+(?:of\s+)?(\d+\.?\d*)\s*(ppm|Da|mDa)", re.IGNORECASE),
]

MISSED_CLEAVAGE_PATTERNS = [
    re.compile(r"(?:up\s+to\s+|maximum\s+|max\.?\s+|allow(?:ing|ed)?\s+)?(\d+)\s+(?:allowed\s+)?missed\s+cleavage", re.IGNORECASE),
    re.compile(r"missed\s+cleavages?\s+(?:(?:was\s+)?set\s+to\s+|of\s+|=\s*|:\s*)?(\d+)", re.IGNORECASE),
]

COLLISION_ENERGY_PATTERNS = [
    re.compile(r"(\d+\.?\d*)\s*%\s*NCE\b", re.IGNORECASE),
    re.compile(r"\bNCE\s*(?:of\s*)?(?:=\s*)?(\d+\.?\d*)\s*%?", re.IGNORECASE),
    re.compile(r"collision\s+energy\s+(?:of\s+)?(\d+\.?\d*)\s*(%|(?:eV|V)\b)", re.IGNORECASE),
]

ACQUISITION_PATTERNS = [
    (re.compile(r"\bDIA\b|data.independent\s+acquisition|\bSWATH\b|\bBoxCar\b", re.IGNORECASE), "data-independent acquisition"),
    (re.compile(r"\bDDA\b|data.dependent\s+acquisition|\bIDA\b", re.IGNORECASE), "data-dependent acquisition"),
    (re.compile(r"\bPRM\b|\bSRM\b|\bMRM\b|parallel\s+reaction\s+monitoring|selected\s+reaction\s+monitoring|multiple\s+reaction\s+monitoring", re.IGNORECASE), "targeted"),
]

SEPARATION_PATTERNS = [
    (re.compile(r"reversed?[\s\-]phase\s+(?:nano|ultra|micro)?[\s\-]?(?:LC|HPLC|liquid\s+chromatography)", re.IGNORECASE), "NT=Reversed-phase chromatography;AC=PRIDE:0000563"),
    (re.compile(r"\bRPLC\b|\bRP-HPLC\b|\bRP-LC\b", re.IGNORECASE), "NT=Reversed-phase chromatography;AC=PRIDE:0000563"),
    (re.compile(r"\bC-?18\b", re.IGNORECASE), "NT=Reversed-phase chromatography;AC=PRIDE:0000563"),
    (re.compile(r"\bnano[\s\-]?LC\b|\bnanoLC\b|\bUHPLC\b|\bUPLC\b", re.IGNORECASE), "NT=Reversed-phase chromatography;AC=PRIDE:0000563"),
    (re.compile(r"\bHPLC\b|high[\s\-]performance\s+liquid\s+chromatography", re.IGNORECASE), "NT=High-performance liquid chromatography;AC=PRIDE:0000565"),
]

IONIZATION_DEFAULT = "NT=electrospray ionization;AC=MS:1000073"


# =============================================================================
# 3. Deterministic parsing helpers
# =============================================================================

TMT_CHANNEL_RE = re.compile(r"(?:^|[^A-Za-z0-9])(12[6-9](?:N|C)?|130[NC]?|131)(?:[^A-Za-z0-9]|$)", re.I)
FRACTION_RE_LIST = [
    re.compile(r"(?:^|[_\-.])fr(?:ac)?0*([0-9]{1,3})(?:[_\-.]|$)", re.I),
    re.compile(r"(?:^|[_\-.])f0*([0-9]{1,3})(?:[_\-.]|$)", re.I),
]
REPLICATE_RE_LIST = [
    re.compile(r"(?:^|[_\-.])rep(?:licate)?0*([0-9]{1,3})(?:[_\-.]|$)", re.I),
    re.compile(r"(?:^|[_\-.])r0*([0-9]{1,3})(?:[_\-.]|$)", re.I),
    re.compile(r"(?:^|[_\-.])(\d{1,3})\.raw$", re.I),
]
TEMP_RE = re.compile(r"(?<!\d)(\d{1,3})\s*C(?![A-Za-z])", re.I)
TIME_RE = re.compile(r"(?<!\d)(\d{1,3})\s*(min|m|h|hr|hrs|day|days|d)(?![A-Za-z])", re.I)


def parse_filename(raw_file: str) -> Dict[str, Any]:
    stem = Path(raw_file).name
    low = stem.lower()
    out = {
        "raw_file": raw_file,
        "basename": stem,
        "fraction": None,
        "replicate": None,
        "temperature": None,
        "time": None,
        "tmt_channel": None,
        "tokens": re.findall(r"[A-Za-z0-9]+", low),
    }
    for rx in FRACTION_RE_LIST:
        m = rx.search(low)
        if m:
            out["fraction"] = str(int(m.group(1)))
            break
    for rx in REPLICATE_RE_LIST:
        m = rx.search(low)
        if m:
            out["replicate"] = str(int(m.group(1)))
            break
    m = TEMP_RE.search(stem)
    if m:
        out["temperature"] = f"{m.group(1)}C"
    m = TIME_RE.search(low)
    if m:
        out["time"] = f"{m.group(1)} {m.group(2)}"
    m = TMT_CHANNEL_RE.search(stem)
    if m:
        out["tmt_channel"] = f"TMT{m.group(1).upper()}"
    return out


# =============================================================================
# 4. Data objects and zip discovery
# =============================================================================

@dataclass
class StudyContext:
    pxd: str
    pub_json: Dict[str, Any]
    pub_txt: str
    raw_files: List[str]
    sections: Dict[str, str]


def discover_zip_members(zf: zipfile.ZipFile) -> Dict[str, Dict[str, str]]:
    members = [m.replace("\\", "/") for m in zf.namelist()]
    out: Dict[str, Dict[str, str]] = defaultdict(dict)

    for m in members:
        mt = re.search(r"(PXD\d+)_PubText\.txt$", m, re.I)
        if mt:
            out[mt.group(1)]["txt"] = m
        mj = re.search(r"(PXD\d+)_PubText\.json$", m, re.I)
        if mj:
            out[mj.group(1)]["json"] = m
        ms = re.search(r"Harmonized_(PXD\d+)\.csv$", m, re.I)
        if ms:
            out[ms.group(1)]["sdrf"] = m
        if m.lower().endswith("samplesubmission.csv"):
            out["__global__"]["sample_submission"] = m

    return out


def load_study_context(zf: zipfile.ZipFile, member_map: Dict[str, Dict[str, str]], pxd: str) -> StudyContext:
    m = member_map[pxd]
    pub_json = parse_json_text(read_zip_text(zf, m["json"]))
    pub_txt = read_zip_text(zf, m["txt"])
    raw_files = list(pub_json.get("Raw Data Files", []))
    sections = {
        k: ("\n".join(pub_json[k]) if isinstance(pub_json.get(k), list) else str(pub_json.get(k, "")))
        for k in ["TITLE", "ABSTRACT", "INTRO", "RESULTS", "DISCUSS", "FIG", "METHODS"]
    }
    return StudyContext(pxd=pxd, pub_json=pub_json, pub_txt=pub_txt, raw_files=raw_files, sections=sections)


def build_corpus(ctx: StudyContext) -> Dict[str, str]:
    corp = {k: norm_text(v) for k, v in ctx.sections.items()}
    corp["TXT"] = norm_text(ctx.pub_txt)
    return corp


# =============================================================================
# 5. Deterministic scanners and normalizers
# =============================================================================

def weighted_regex_search(corpus: Dict[str, str], patterns: List[Tuple[re.Pattern, str]]) -> Tuple[Optional[str], Optional[str], Optional[float], Optional[str]]:
    hits: List[Tuple[str, float, str, str]] = []
    for section, text in corpus.items():
        for pat, value in patterns:
            m = pat.search(text)
            if m:
                snippet = text[max(0, m.start() - 100): m.end() + 100]
                hits.append((value, SECTION_WEIGHTS.get(section, 0.0), section, snippet))
    if not hits:
        return None, None, None, None
    hits = sorted(hits, key=lambda x: (-x[1], x[2], x[0]))
    value, score, section, snippet = hits[0]
    return value, section, score, snippet


def normalize_instrument(raw: str) -> str:
    key = norm_text(raw)
    for name, ac in INSTRUMENT_ACCESSIONS.items():
        if name in key:
            return f"NT={raw.strip()};AC={ac}"
    return f"NT={raw.strip()}"


def normalize_fragmentation(raw: str) -> str:
    key = norm_text(raw)
    canonical = raw.strip()
    if key in {"hcd", "high-energy collisional dissociation"}:
        canonical = "HCD"
    elif key in {"cid", "collision-induced dissociation"}:
        canonical = "collision-induced dissociation"
    elif key in {"etd", "electron transfer dissociation"}:
        canonical = "ETD"
    elif key in {"ecd", "electron capture dissociation"}:
        canonical = "ECD"
    elif key in {"ethcd", "etcid"}:
        canonical = "EThcD"
    elif key in {"uvpd"}:
        canonical = "UVPD"

    for name, ac in FRAGMENTATION_ACCESSIONS.items():
        if name in key:
            return f"NT={canonical};AC={ac}"
    return f"NT={canonical}"


def normalize_cleavage_agent(raw: str) -> str:
    key = norm_text(raw)
    for name, ac in CLEAVAGE_AGENT_ACCESSIONS.items():
        if name in key:
            return f"NT={raw.strip()};AC={ac}"
    return f"NT={raw.strip()}"


def normalize_label(raw: str) -> str:
    key = norm_text(raw)
    if "tmt" in key and re.search(r"\b6\b|6plex", key):
        return "NT=TMT6plex;AC=MS:1001572"
    if "tmt" in key and re.search(r"\b10\b|10plex", key):
        return "NT=TMT10plex;AC=MS:1001983"
    if "tmt" in key and (re.search(r"\b11\b|11plex", key) or "tmtpro" in key):
        return "NT=TMT11plex;AC=MS:1003190"
    for name, ac in LABEL_ACCESSIONS.items():
        if name in key:
            pretty = raw.strip() if raw.strip() else name
            return f"NT={pretty};AC={ac}"
    return f"NT={raw.strip()}"


def normalize_modification(raw: str) -> str:
    key = norm_text(raw)
    for name, info in MODIFICATION_UNIMOD.items():
        if name in key:
            nt = raw.strip()
            parts = [f"NT={nt}", f"AC={info['ac']}"]
            if "pp" in info:
                parts.append(f"PP={info['pp']}")
            parts.append(f"TA={info['ta']}")
            parts.append(f"MT={info['mt']}")
            return ";".join(parts)
    return f"NT={raw.strip()}"


def normalize_ms2_analyzer(raw: str) -> str:
    key = norm_text(raw)
    for name, ac in MS2_ANALYZER_ACCESSIONS.items():
        if name in key:
            return f"NT={raw.strip()};AC={ac}"
    return f"NT={raw.strip()}"


def infer_ms2_from_instrument(instrument_sdrf: Optional[str]) -> Optional[str]:
    if not instrument_sdrf:
        return None
    low = instrument_sdrf.lower()
    if "orbitrap" in low:
        return "NT=Orbitrap;AC=MS:1000484"
    if "tof" in low:
        return "NT=time-of-flight;AC=MS:1000084"
    if "ion trap" in low or ("ltq" in low and "orbitrap" not in low):
        return "NT=ion trap;AC=MS:1000264"
    return None


def normalize_organism(raw: str) -> str:
    key = norm_text(raw)
    if key in COMMON_ORGANISMS:
        return COMMON_ORGANISMS[key]
    parts = raw.strip().split()
    if len(parts) >= 2:
        return " ".join([parts[0].capitalize()] + [p.lower() for p in parts[1:]])
    return raw.strip().capitalize()


def normalize_reduction(raw: str) -> str:
    key = norm_text(raw)
    for k, v in REDUCTION_REAGENTS.items():
        if k in key:
            return v
    return raw.strip()


def normalize_alkylation(raw: str) -> str:
    key = norm_text(raw)
    for k, v in ALKYLATION_REAGENTS.items():
        if k in key:
            return v
    return raw.strip()


def normalize_disease(raw: str) -> str:
    key = norm_text(raw)
    if key in {"healthy", "control", "normal", "wt", "wild type", "wild-type"}:
        return "normal"
    return raw.strip()


def normalize_sex(raw: str) -> str:
    key = norm_text(raw)
    if key in {"male", "m"}:
        return "Male"
    if key in {"female", "f"}:
        return "Female"
    return raw.strip()


def normalize_acquisition(raw: str) -> str:
    key = norm_text(raw)
    if "data-independent" in key or "dia" in key or "swath" in key:
        return "data-independent acquisition"
    if "data-dependent" in key or "dda" in key or "ida" in key:
        return "data-dependent acquisition"
    if "targeted" in key or "prm" in key or "srm" in key or "mrm" in key:
        return "targeted"
    return raw.strip()


def normalize_tolerance(value: str, unit: str) -> str:
    if unit.lower() == "mda":
        return f"{float(value) / 1000:.4g} Da"
    return f"{value} {unit}"


def infer_material_type(cell_line: Optional[str], organism_part: Optional[str], cell_type: Optional[str]) -> Optional[str]:
    cl = norm_text(cell_line or "")
    op = norm_text(organism_part or "")
    ct = norm_text(cell_type or "")
    if cl and cl not in {"not applicable", "not available", "na", "n/a"}:
        return "cell"
    if op:
        if any(x in op for x in ["plasma", "serum", "urine", "milk", "blood", "saliva"]):
            return "organism part"
        return "tissue"
    if ct:
        return "cell"
    return None


# =============================================================================
# 6. Safe deterministic extractors
# =============================================================================

def extract_study_level(ctx: StudyContext) -> Dict[str, Tuple[Any, str]]:
    corpus = build_corpus(ctx)
    title_abstract = " ".join([corpus.get("TITLE", ""), corpus.get("ABSTRACT", "")])
    full_text = " ".join(corpus.values())
    methods_text = corpus.get("METHODS", "")

    out: Dict[str, Tuple[Any, str]] = {}

    # Organism
    org_val, org_sec, _, _ = weighted_regex_search({"TITLE": title_abstract, "ABSTRACT": title_abstract, "TXT": title_abstract}, [(re.compile(re.escape(k), re.IGNORECASE), v) for k, v in COMMON_ORGANISMS.items()])
    if org_val:
        out["Characteristics[Organism]"] = (normalize_organism(org_val), f"text:{org_sec}")

    # Organism part
    op_val, op_sec, _, _ = weighted_regex_search(corpus, ORGANISM_PART_PATTERNS)
    if op_val:
        out["Characteristics[OrganismPart]"] = (op_val, f"text:{op_sec}")

    # Disease
    disease_val, disease_sec, _, _ = weighted_regex_search({"TITLE": title_abstract, "ABSTRACT": title_abstract, "TXT": title_abstract}, DISEASE_PATTERNS)
    if disease_val:
        out["Characteristics[Disease]"] = (normalize_disease(disease_val), f"text:{disease_sec}")

    # Sex
    sex_val, sex_sec, _, _ = weighted_regex_search({"TITLE": title_abstract, "ABSTRACT": title_abstract, "TXT": title_abstract}, SEX_PATTERNS)
    if sex_val:
        out["Characteristics[Sex]"] = (normalize_sex(sex_val), f"text:{sex_sec}")

    # Ancestry
    anc_val, anc_sec, _, _ = weighted_regex_search({"TITLE": title_abstract, "ABSTRACT": title_abstract, "TXT": title_abstract}, ANCESTRY_PATTERNS)
    if anc_val:
        out["Characteristics[AncestryCategory]"] = (anc_val, f"text:{anc_sec}")

    # Developmental stage
    dev_val, dev_sec, _, _ = weighted_regex_search(corpus, DEVELOPMENTAL_STAGE_PATTERNS)
    if dev_val:
        out["Characteristics[DevelopmentalStage]"] = (dev_val, f"text:{dev_sec}")

    # Reduction reagent
    rr_val, rr_sec, _, _ = weighted_regex_search(corpus, [(re.compile(k, re.IGNORECASE), v) for k, v in REDUCTION_REAGENTS.items()])
    if rr_val:
        out["Characteristics[ReductionReagent]"] = (normalize_reduction(rr_val), f"text:{rr_sec}")

    # Alkylation reagent
    ar_val, ar_sec, _, _ = weighted_regex_search(corpus, [(re.compile(k, re.IGNORECASE), v) for k, v in ALKYLATION_REAGENTS.items()])
    if ar_val:
        out["Characteristics[AlkylationReagent]"] = (normalize_alkylation(ar_val), f"text:{ar_sec}")

    # Cleavage agent
    ca_val, ca_sec, _, _ = weighted_regex_search(corpus, [(re.compile(k, re.IGNORECASE), k) for k in CLEAVAGE_AGENT_ACCESSIONS.keys()])
    if ca_val:
        out["Characteristics[CleavageAgent]"] = (normalize_cleavage_agent(ca_val), f"text:{ca_sec}")

    # Instrument
    inst_val, inst_sec, _, _ = weighted_regex_search(corpus, [(re.compile(k, re.IGNORECASE), k) for k in INSTRUMENT_ACCESSIONS.keys()])
    if inst_val:
        norm_inst = normalize_instrument(inst_val)
        out["Comment[Instrument]"] = (norm_inst, f"text:{inst_sec}")
        ms2 = infer_ms2_from_instrument(norm_inst)
        if ms2:
            out["Comment[MS2MassAnalyzer]"] = (ms2, f"derived_from_instrument:{inst_sec}")

    # Fragmentation
    frag_val, frag_sec, _, _ = weighted_regex_search(corpus, [(re.compile(k, re.IGNORECASE), k) for k in FRAGMENTATION_ACCESSIONS.keys()])
    if frag_val:
        out["Comment[FragmentationMethod]"] = (normalize_fragmentation(frag_val), f"text:{frag_sec}")

    # Acquisition
    acq_val, acq_sec, _, _ = weighted_regex_search(corpus, ACQUISITION_PATTERNS)
    if acq_val:
        out["Comment[AcquisitionMethod]"] = (normalize_acquisition(acq_val), f"text:{acq_sec}")

    # Enrichment
    enr_val, enr_sec, _, _ = weighted_regex_search(corpus, ENRICHMENT_PATTERNS)
    if enr_val:
        out["Comment[EnrichmentMethod]"] = (enr_val, f"text:{enr_sec}")

    # Fractionation
    fracm_val, fracm_sec, _, _ = weighted_regex_search(corpus, FRACTIONATION_PATTERNS)
    if fracm_val:
        out["Comment[FractionationMethod]"] = (fracm_val, f"text:{fracm_sec}")

    # Separation
    sep_val, sep_sec, _, _ = weighted_regex_search(corpus, SEPARATION_PATTERNS)
    if sep_val:
        out["Comment[Separation]"] = (sep_val, f"text:{sep_sec}")

    # Tolerances
    for sec, text in corpus.items():
        for pat in PRECURSOR_TOL_PATTERNS:
            m = pat.search(text)
            if m and "Comment[PrecursorMassTolerance]" not in out:
                out["Comment[PrecursorMassTolerance]"] = (normalize_tolerance(m.group(1), m.group(2)), f"text:{sec}")
                break
        for pat in FRAGMENT_TOL_PATTERNS:
            m = pat.search(text)
            if m and "Comment[FragmentMassTolerance]" not in out:
                out["Comment[FragmentMassTolerance]"] = (normalize_tolerance(m.group(1), m.group(2)), f"text:{sec}")
                break

    # Missed cleavages
    for sec, text in corpus.items():
        for pat in MISSED_CLEAVAGE_PATTERNS:
            m = pat.search(text)
            if m and "Comment[NumberOfMissedCleavages]" not in out:
                out["Comment[NumberOfMissedCleavages]"] = (str(m.group(1)), f"text:{sec}")
                break

    # Collision energy
    for sec, text in corpus.items():
        for pat in COLLISION_ENERGY_PATTERNS:
            m = pat.search(text)
            if m and "Comment[CollisionEnergy]" not in out:
                full = m.group(0)
                val = m.group(1).rstrip(".")
                if "%" in full and "nce" in full.lower():
                    out["Comment[CollisionEnergy]"] = (f"{val}% NCE", f"text:{sec}")
                elif "nce" in full.lower():
                    out["Comment[CollisionEnergy]"] = (f"{val} NCE", f"text:{sec}")
                elif "ev" in full.lower():
                    out["Comment[CollisionEnergy]"] = (f"{val} eV", f"text:{sec}")
                else:
                    out["Comment[CollisionEnergy]"] = (f"{val}%", f"text:{sec}")
                break

    # Label (safe only if explicitly present)
    label_hits = []
    for sec, text in corpus.items():
        if any(x in text for x in ["label free", "label-free", "lfq"]):
            label_hits.append(("label free sample", SECTION_WEIGHTS.get(sec, 0.0), sec))
        if "tmtpro" in text:
            label_hits.append(("TMTpro", SECTION_WEIGHTS.get(sec, 0.0), sec))
        if re.search(r"\btmt\b", text):
            if re.search(r"\b10\s*plex\b|\b10plex\b", text):
                label_hits.append(("TMT10plex", SECTION_WEIGHTS.get(sec, 0.0), sec))
            elif re.search(r"\b11\s*plex\b|\b11plex\b", text):
                label_hits.append(("TMT11plex", SECTION_WEIGHTS.get(sec, 0.0), sec))
            elif re.search(r"\b6\s*plex\b|\b6plex\b", text):
                label_hits.append(("TMT6plex", SECTION_WEIGHTS.get(sec, 0.0), sec))
        if re.search(r"\bitraq\b", text):
            if re.search(r"\b8\s*plex\b|\b8plex\b", text):
                label_hits.append(("iTRAQ8plex", SECTION_WEIGHTS.get(sec, 0.0), sec))
            else:
                label_hits.append(("iTRAQ4plex", SECTION_WEIGHTS.get(sec, 0.0), sec))
        if re.search(r"\bsilac\b", text):
            label_hits.append(("SILAC", SECTION_WEIGHTS.get(sec, 0.0), sec))
    if label_hits:
        label_hits = sorted(label_hits, key=lambda x: (-x[1], x[2], x[0]))
        lv, _, ls = label_hits[0]
        out["Characteristics[Label]"] = (normalize_label(lv), f"text:{ls}")

    # Modifications (safe bounded set only)
    mods: List[str] = []
    seen_mods = set()
    for sec, text in corpus.items():
        for pat, sdrf in MOD_SCAN_PATTERNS:
            if pat.search(text) and sdrf not in seen_mods:
                mods.append(sdrf)
                seen_mods.add(sdrf)
    # Optional TMT fixed mods only when TMT explicit in text
    if "Characteristics[Label]" in out and "tmt" in out["Characteristics[Label]"][0].lower():
        tmt_mods = [
            "NT=TMT6plex;AC=UNIMOD:737;TA=K;MT=Fixed",
            "NT=TMT6plex;AC=UNIMOD:737;PP=Any N-term;MT=Fixed",
        ]
        for tm in tmt_mods:
            if tm not in seen_mods:
                mods.append(tm)
                seen_mods.add(tm)
    for i, mod in enumerate(mods[:4]):
        key = "Characteristics[Modification]" if i == 0 else f"Characteristics[Modification].{i}"
        out[key] = (mod, "text:structural_mod_scan")

    # Synthetic peptide
    for sec, text in corpus.items():
        if any(p.search(text) for p in SYNTHETIC_PEPTIDE_PATTERNS):
            out["Characteristics[SyntheticPeptide]"] = ("synthetic", f"text:{sec}")
            break

    # Material type (derived only from already extracted fields)
    mt = infer_material_type(
        None,
        out.get("Characteristics[OrganismPart]", (None,))[0],
        out.get("Characteristics[CellType]", (None,))[0],
    )
    if mt:
        out["Characteristics[MaterialType]"] = (mt, "derived:material_type")

    # Ionization type — safe default for LC-MS proteomics
    out["Comment[IonizationType]"] = (IONIZATION_DEFAULT, "default:safe_lc_ms")

    return out


def extract_row_level(ctx: StudyContext, raw_file: str, study_level: Dict[str, Tuple[Any, str]]) -> Dict[str, Tuple[Any, str]]:
    parsed = parse_filename(raw_file)
    row: Dict[str, Tuple[Any, str]] = {}

    # Identity
    row["Raw Data File"] = (raw_file, "identity")

    # Filename-derived fields
    if parsed["replicate"] is not None:
        row["Characteristics[BiologicalReplicate]"] = (parsed["replicate"], "filename:replicate")
    if parsed["fraction"] is not None:
        row["Comment[FractionIdentifier]"] = (parsed["fraction"], "filename:fraction")
        row["FactorValue[FractionIdentifier]"] = (parsed["fraction"], "filename:fraction")
    if parsed["temperature"] is not None:
        row["FactorValue[Temperature]"] = (parsed["temperature"], "filename:temperature")
        row["Characteristics[Temperature]"] = (parsed["temperature"], "filename:temperature")
    if parsed["time"] is not None:
        row["Characteristics[Time]"] = (parsed["time"], "filename:time")

    # Safe label from filename TMT channel only if study already indicates TMT family
    if parsed["tmt_channel"] is not None:
        study_label = study_level.get("Characteristics[Label]", (None,))[0]
        if study_label and "tmt" in study_label.lower():
            row["Characteristics[Label]"] = (f"NT={parsed['tmt_channel']}", "filename:tmt_channel")

    return row


# =============================================================================
# 7. LLM todo builder
# =============================================================================


def build_llm_todo(rows_df: pd.DataFrame, provenance_df: pd.DataFrame) -> pd.DataFrame:
    todo_rows = []
    for _, row in rows_df.iterrows():
        pxd = row["PXD"]
        raw_file = row["Raw Data File"]
        for col in SUBMISSION_COLUMNS:
            if col in {"ID", "PXD", "Raw Data File"}:
                continue
            val = row.get(col)
            if is_na_like(val):
                todo_rows.append({
                    "PXD": pxd,
                    "Raw Data File": raw_file,
                    "column": col,
                    "current_value": None,
                    "reason": "not deterministically extracted",
                })
    todo = pd.DataFrame(todo_rows)
    if len(todo) == 0:
        return todo
    return todo.sort_values(["PXD", "Raw Data File", "column"]).reset_index(drop=True)


# =============================================================================
# 8. Builders for test and train modes
# =============================================================================


def build_empty_submission_row() -> Dict[str, Any]:
    return {c: "Not Applicable" for c in SUBMISSION_COLUMNS}


def fill_record(record: Dict[str, Any], extracted: Dict[str, Tuple[Any, str]], pxd: str) -> Dict[str, str]:
    provenance: Dict[str, str] = {}
    record["PXD"] = pxd
    for field, (value, source) in extracted.items():
        if field in record and field in DETERMINISTIC_FIELDS and value is not None:
            record[field] = value
            provenance[field] = source
    return provenance


def process_test_mode(zf: zipfile.ZipFile, member_map: Dict[str, Dict[str, str]], out_dir: Path) -> None:
    sample_member = member_map["__global__"].get("sample_submission")
    if not sample_member:
        raise RuntimeError("SampleSubmission.csv not found in ZIP")

    sample_df = pd.read_csv(pd.io.common.BytesIO(zf.read(sample_member)))
    test_pxds = sorted(sample_df["PXD"].astype(str).unique().tolist())

    all_records = []
    prov_rows = []

    for pxd in test_pxds:
        if pxd not in member_map or "json" not in member_map[pxd] or "txt" not in member_map[pxd]:
            continue
        ctx = load_study_context(zf, member_map, pxd)
        study_level = extract_study_level(ctx)

        for raw_file in ctx.raw_files:
            record = build_empty_submission_row()
            record["Raw Data File"] = raw_file
            provenance = {}
            provenance.update(fill_record(record, study_level, pxd))
            row_level = extract_row_level(ctx, raw_file, study_level)
            provenance.update(fill_record(record, row_level, pxd))
            all_records.append(record)
            for field, source in provenance.items():
                prov_rows.append({
                    "PXD": pxd,
                    "Raw Data File": raw_file,
                    "field": field,
                    "source": source,
                    "value": record[field],
                })

    out_df = pd.DataFrame(all_records)
    if len(out_df) == 0:
        raise RuntimeError("No test rows were generated")

    # Align with sample order as closely as possible by PXD + Raw Data File occurrence order.
    out_df.insert(0, "ID", range(1, len(out_df) + 1))
    out_df = out_df[SUBMISSION_COLUMNS]
    out_df.to_csv(out_dir / "deterministic_submission.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    out_df.to_csv(out_dir / "deterministic_rows.tsv", sep="\t", index=False)

    prov_df = pd.DataFrame(prov_rows)
    llm_todo = build_llm_todo(out_df, prov_df)
    llm_todo.to_csv(out_dir / "llm_todo.tsv", sep="\t", index=False)

    summary = {
        "mode": "test",
        "n_pxds": len(set(out_df["PXD"])),
        "n_rows": len(out_df),
        "n_fields_total": len(SUBMISSION_COLUMNS) - 3,
        "n_fields_deterministic_scope": len(DETERMINISTIC_FIELDS) - 2,  # excluding PXD and Raw Data File
        "filled_cell_count": int((out_df.replace("Not Applicable", pd.NA).notna().sum().sum()) - len(out_df) * 3),
        "llm_todo_rows": int(len(llm_todo)),
    }
    with open(out_dir / "extraction_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def process_train_mode(zf: zipfile.ZipFile, member_map: Dict[str, Dict[str, str]], out_dir: Path) -> None:
    rows = []
    for pxd, members in sorted(member_map.items()):
        if pxd == "__global__":
            continue
        if not {"json", "txt", "sdrf"}.issubset(set(members.keys())):
            continue

        ctx = load_study_context(zf, member_map, pxd)
        truth_df = pd.read_csv(pd.io.common.BytesIO(zf.read(members["sdrf"])))
        study_level = extract_study_level(ctx)

        for raw_file in ctx.raw_files:
            row_level = extract_row_level(ctx, raw_file, study_level)
            extracted = {**study_level, **row_level}
            for field, (value, source) in extracted.items():
                if field in DETERMINISTIC_FIELDS:
                    rows.append({
                        "PXD": pxd,
                        "Raw Data File": raw_file,
                        "field": field,
                        "predicted": value,
                        "source": source,
                    })

    diag_df = pd.DataFrame(rows)
    diag_df.to_csv(out_dir / "deterministic_rows.tsv", sep="\t", index=False)
    with open(out_dir / "extraction_summary.json", "w", encoding="utf-8") as f:
        json.dump({"mode": "train", "n_rows": len(diag_df)}, f, indent=2)


# =============================================================================
# 9. Main
# =============================================================================


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="Path to competition ZIP")
    ap.add_argument("--mode", choices=["test", "train"], required=True, help="Run mode")
    ap.add_argument("--out", required=True, help="Output directory")
    args = ap.parse_args()

    zip_path = Path(args.zip)
    out_dir = Path(args.out)
    safe_mkdir(out_dir)

    with zipfile.ZipFile(zip_path, "r") as zf:
        member_map = discover_zip_members(zf)
        if args.mode == "test":
            process_test_mode(zf, member_map, out_dir)
        else:
            process_train_mode(zf, member_map, out_dir)

    print(f"Done. Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
