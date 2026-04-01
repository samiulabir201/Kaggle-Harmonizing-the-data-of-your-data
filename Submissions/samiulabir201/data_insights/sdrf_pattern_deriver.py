#!/usr/bin/env python3
"""
Derive SDRF annotation patterns from the Kaggle training data with NO guessing,
NO fallbacks, and NO LLMs.

What this script does:
- Reads training SDRFs and matching PubText JSON/TXT files from the competition zip
- Extracts actual, observed annotation values per PXD
- For every non-empty SDRF cell, records only what can be proven directly from:
    1) raw filename
    2) PubText JSON sections / TXT exact or normalized text match
    3) ontology reverse mapping tables (exact aliases only)
- Produces pattern-centric outputs so you can inspect whether fields follow one or more
  reusable structures for downstream tasks

What this script does NOT do:
- No guessing
- No heuristic fallback labels like "probably label-free"
- No LLM
- No inferred chemistry from reagents (e.g. iodoacetamide -> carbamidomethyl) unless the
  SDRF value itself or an exact alias is explicitly present in text

Recommended usage on local Windows:
    python sdrf_pattern_deriver.py --zip "C:\path\to\harmonizing-the-data-of-your-data.zip" --out "C:\path\to\out"

Outputs:
- pxd_field_values.tsv
- cell_provenance.tsv
- field_pattern_summary.tsv
- pxd_pattern_summary.tsv
- unresolved_values.tsv
- pattern_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Iterable, Any

import pandas as pd


# =========================
# 0. Utilities
# =========================

def norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def norm_text(s: str) -> str:
    s = s.lower()
    s = s.replace("’", "'").replace("`", "'")
    s = re.sub(r"[\t\r\n]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    s = str(v).strip()
    return s == "" or s.lower() in {"nan", "none"}


def is_na_like(v: Any) -> bool:
    if is_missing(v):
        return True
    s = str(v).strip().lower()
    return s in {
        "not applicable", "not_applicable", "n/a", "na", "null", "none", "unknown"
    }


def unique_non_na(series: pd.Series) -> List[str]:
    vals = []
    seen = set()
    for v in series.tolist():
        if is_na_like(v):
            continue
        s = str(v).strip()
        if s not in seen:
            seen.add(s)
            vals.append(s)
    return vals


def parse_sdrf_column(col: str) -> Dict[str, Any]:
    out = {
        "full_column": col,
        "family": "other",
        "base_name": col,
        "slot": 0,
    }
    m = re.match(r"^(Characteristics|Comment|FactorValue)\[(.+?)\](?:\.(\d+))?$", col)
    if m:
        out["family"] = m.group(1)
        out["base_name"] = m.group(2)
        out["slot"] = int(m.group(3) or 0)
    return out


# =========================
# 1. Minimal exact reverse maps
#    (ONLY exact aliases / canonicalizations, no inference)
# =========================

REVERSE_ALIASES: Dict[str, List[str]] = {
    # organisms
    "Homo sapiens": ["homo sapiens", "human"],
    "Mus musculus": ["mus musculus", "mouse", "murine"],
    "Bos taurus": ["bos taurus", "bovine"],
    "Saccharomyces cerevisiae": ["saccharomyces cerevisiae", "yeast"],
    "Escherichia coli": ["escherichia coli", "e. coli"],
    "Plasmodium falciparum": ["plasmodium falciparum"],
    "Chlorocebus sabaeus": ["chlorocebus sabaeus", "african green monkey", "vero e6", "vero"],

    # instruments
    "NT=Q Exactive;AC=MS:1001911": ["q exactive"],
    "NT=Q Exactive Plus;AC=MS:1002634": ["q exactive plus"],
    "NT=Q Exactive HF;AC=MS:1002523": ["q exactive hf"],
    "NT=Q Exactive HF-X;AC=MS:1002877": ["q exactive hf-x"],
    "NT=Orbitrap Fusion;AC=MS:1002415": ["orbitrap fusion"],
    "NT=Orbitrap Fusion Lumos;AC=MS:1002732": ["orbitrap fusion lumos", "fusion lumos"],
    "NT=LTQ Orbitrap Velos;AC=MS:1001742": ["ltq orbitrap velos", "orbitrap velos"],
    "NT=LTQ Orbitrap Elite;AC=MS:1001910": ["ltq orbitrap elite", "orbitrap elite"],
    "NT=LTQ Orbitrap XL;AC=MS:1001876": ["ltq-orbitrap xl", "ltq orbitrap xl"],
    "NT=LTQ Orbitrap;AC=MS:1000449": ["ltq orbitrap"],
    "NT=LTQ;AC=MS:1000447": ["ltq"],
    "NT=Orbitrap Exploris 480;AC=MS:1003028": ["orbitrap exploris 480"],

    # analyzers
    "AC=MS:1000484;NT=Orbitrap": ["orbitrap"],
    "AC=MS:1000264;NT=ion trap": ["ion trap", "ion-trap"],

    # fragmentation
    "AC=MS:1000422;NT=HCD": ["hcd"],
    "AC=MS:1000133;NT=CID": ["cid", "collision-induced dissociation", "collision induced dissociation"],
    "ETD": ["etd", "electron transfer dissociation"],
    "EThcD": ["ethcd"],

    # cleavage agents
    "AC=MS:1001251;NT=Trypsin": ["trypsin"],
    "AC=MS:1001313;NT=Trypsin/P": ["trypsin/p"],
    "AC=MS:1001309;NT=Lys-C": ["lys-c", "lys c"],
    "AC=MS:1001306;NT=Chymotrypsin": ["chymotrypsin"],
    "AC=MS:1001307;NT=Asp-N": ["asp-n"],
    "AC=MS:1001917;NT=Glu-C": ["glu-c", "v8"],
    "AC=MS:1001956;NT=unspecific cleavage": ["unspecific cleavage"],

    # labels
    "AC=MS:1002038;NT=label free sample": ["label free", "label-free", "label free sample", "lfq"],
    "AC=MS:1002624;NT=iTRAQ reagent 114": ["itraq 114", "iTRAQ reagent 114"],
    "AC=MS:1002625;NT=iTRAQ reagent 115": ["itraq 115", "iTRAQ reagent 115"],
    "AC=MS:1002626;NT=iTRAQ reagent 116": ["itraq 116", "iTRAQ reagent 116"],
    "AC=MS:1002627;NT=iTRAQ reagent 117": ["itraq 117", "iTRAQ reagent 117"],
    "TMT126": ["tmt126"],
    "TMT127N": ["tmt127n"],
    "TMT127C": ["tmt127c"],
    "TMT128N": ["tmt128n"],
    "TMT128C": ["tmt128c"],
    "TMT129N": ["tmt129n"],
    "TMT129C": ["tmt129c"],
    "TMT130N": ["tmt130n"],
    "TMT130C": ["tmt130c"],
    "TMT131": ["tmt131"],

    # modifications (exact alias family only, no chemistry inference)
    "NT=Carbamidomethyl;AC=UNIMOD:4;TA=C;MT=Fixed": ["carbamidomethyl"],
    "NT=Oxidation;AC=UNIMOD:35;TA=M;MT=Variable": ["oxidation"],
    "NT=Acetyl;AC=UNIMOD:1;PP=Protein N-term;MT=Variable": ["acetyl", "n-terminal acetylation", "n terminal acetylation"],
    "NT=deamidated;AC=UNIMOD:7;TA=N,Q;MT=Variable": ["deamidated", "deamidation"],
    "NT=Phospho;AC=UNIMOD:21;TA=S,T,Y;MT=Variable": ["phospho", "phosphorylation"],
    "NT=GlyGly;AC=UNIMOD:121;TA=K;MT=Variable": ["glygly", "digly"],

    # fractionation / separation
    "NT=High-pH reversed-phase chromatography;AC=PRIDE:0000564": ["high-ph reversed-phase", "high ph reversed-phase", "basic reversed-phase", "brp", "high ph rp"],
    "NT=Strong cation-exchange chromatography (SCX);AC=PRIDE:0000561": ["scx", "strong cation exchange"],
    "NT=strong anion-exchange chromatography;AC=PRIDE:0000558": ["sax", "strong anion exchange"],
    "NT=SDS-PAGE;AC=PRIDE:0000124": ["sds-page", "sds page"],
    "NT=Reversed-phase chromatography;AC=PRIDE:0000563": ["reversed-phase chromatography", "reversed phase chromatography"],

    # common literal disease/control strings
    "normal": ["normal", "healthy", "control"],
    "control": ["control", "healthy", "normal"],
}


# =========================
# 2. Filename parser (exact token extraction only)
# =========================

TMT_CHANNEL_RE = re.compile(r"(?:^|[^A-Za-z0-9])(12[6-9](?:N|C)?|130[NC]?|131)(?:[^A-Za-z0-9]|$)", re.I)
ITRAQ_RE = re.compile(r"(?:itraq[_\- ]?)(114|115|116|117)", re.I)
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
DIA_RE = re.compile(r"\bdia\b", re.I)
DDA_RE = re.compile(r"\bdda\b", re.I)
SILAC_HEAVY_RE = re.compile(r"\bheavy\b", re.I)
SILAC_LIGHT_RE = re.compile(r"\blight\b", re.I)
SILAC_MEDIUM_RE = re.compile(r"\bmedium\b", re.I)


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
        "itraq_channel": None,
        "silac_state": None,
        "acquisition_method": None,
        "tokens": re.findall(r"[A-Za-z0-9]+", low),
    }

    for rx in FRACTION_RE_LIST:
        m = rx.search(low)
        if m:
            out["fraction"] = m.group(1)
            break

    for rx in REPLICATE_RE_LIST:
        m = rx.search(low)
        if m:
            out["replicate"] = m.group(1)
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

    m = ITRAQ_RE.search(low)
    if m:
        out["itraq_channel"] = m.group(1)

    if SILAC_HEAVY_RE.search(low):
        out["silac_state"] = "heavy"
    elif SILAC_MEDIUM_RE.search(low):
        out["silac_state"] = "medium"
    elif SILAC_LIGHT_RE.search(low):
        out["silac_state"] = "light"

    if DIA_RE.search(low):
        out["acquisition_method"] = "DIA"
    elif DDA_RE.search(low):
        out["acquisition_method"] = "DDA"

    return out


# =========================
# 3. Archive loader
# =========================

@dataclass
class Study:
    pxd: str
    sdrf: pd.DataFrame
    pub_json: Dict[str, Any]
    pub_txt: str
    raw_files: List[str]
    sections: Dict[str, str]
    filename_table: pd.DataFrame


def read_zip_text(zf: zipfile.ZipFile, name: str) -> str:
    return zf.read(name).decode("utf-8", errors="replace")


def find_member(members: List[str], pattern: str) -> Optional[str]:
    rx = re.compile(pattern)
    for m in members:
        if rx.search(m.replace("\\", "/")):
            return m
    return None


def load_training_studies(zip_path: Path) -> List[Study]:
    studies: List[Study] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m.replace("\\", "/") for m in zf.namelist()]

        # Debug dump
        print("ZIP members:", len(members))
        print("First 40 entries:")
        for x in members[:40]:
            print("  ", x)

        # ---- discover SDRF files robustly ----
        # supports:
        #   .../Training_SDRFs/HarmonizedFiles/Harmonized_PXDxxxxxx.csv
        #   .../HarmonizedFiles/Harmonized_PXDxxxxxx.csv
        #   .../Harmonized_PXDxxxxxx.csv
        pxd_to_sdrf = {}
        for m in members:
            mm = re.search(r"Harmonized_(PXD\d+)\.csv$", m, re.I)
            if mm:
                pxd_to_sdrf[mm.group(1)] = m

        print("Discovered SDRFs:", len(pxd_to_sdrf))

        # ---- discover PubText JSON/TXT robustly ----
        pxd_to_json = {}
        pxd_to_txt = {}

        for m in members:
            mj = re.search(r"(PXD\d+)_PubText\.json$", m, re.I)
            if mj:
                pxd_to_json[mj.group(1)] = m

            mt = re.search(r"(PXD\d+)_PubText\.txt$", m, re.I)
            if mt:
                pxd_to_txt[mt.group(1)] = m

        print("Discovered PubText JSON:", len(pxd_to_json))
        print("Discovered PubText TXT :", len(pxd_to_txt))

        common_pxds = sorted(set(pxd_to_sdrf) & set(pxd_to_json) & set(pxd_to_txt))
        print("Common train PXDs:", len(common_pxds))

        for pxd in common_pxds:
            sdrf_member = pxd_to_sdrf[pxd]
            pub_json_member = pxd_to_json[pxd]
            pub_txt_member = pxd_to_txt[pxd]

            try:
                sdrf_df = pd.read_csv(zf.open(sdrf_member))
                pub_json = json.loads(read_zip_text(zf, pub_json_member))
                pub_txt = read_zip_text(zf, pub_txt_member)
            except Exception as e:
                print(f"Skipping {pxd} due to read error: {e}")
                continue

            raw_files = list(pub_json.get("Raw Data Files", []))
            sections = {
                k: ("\n".join(pub_json[k]) if isinstance(pub_json.get(k), list) else str(pub_json.get(k, "")))
                for k in ["TITLE", "ABSTRACT", "INTRO", "RESULTS", "DISCUSS", "FIG", "METHODS"]
            }
            filename_table = pd.DataFrame([parse_filename(rf) for rf in raw_files]) if raw_files else pd.DataFrame()

            studies.append(
                Study(
                    pxd=pxd,
                    sdrf=sdrf_df,
                    pub_json=pub_json,
                    pub_txt=pub_txt,
                    raw_files=raw_files,
                    sections=sections,
                    filename_table=filename_table,
                )
            )

    return studies

# =========================
# 4. Exact provenance engine
# =========================

@dataclass
class ProvenanceRecord:
    pxd: str
    row_index: int
    raw_file: Optional[str]
    column: str
    family: str
    base_name: str
    slot: int
    value: str
    source_layer: str                # filename | text_exact | text_alias | unresolved
    source_section: str              # filename | TITLE | ABSTRACT | ... | TXT | unresolved
    evidence_strength: str           # exact | alias | unresolved
    evidence: str
    matched_alias: str
    varies_within_pxd: bool
    varies_within_raw_file: bool


def build_section_corpus(study: Study) -> Dict[str, str]:
    corp = {}
    for k, v in study.sections.items():
        corp[k] = norm_text(v)
    corp["TXT"] = norm_text(study.pub_txt)
    return corp


def exact_in_text(value: str, corpus: Dict[str, str]) -> Tuple[Optional[str], Optional[str]]:
    target = norm_text(value)
    if not target:
        return None, None
    for section, txt in corpus.items():
        idx = txt.find(target)
        if idx >= 0:
            snippet = txt[max(0, idx - 100): idx + min(len(target) + 100, len(txt) - idx)]
            return section, snippet
    return None, None


def alias_in_text(value: str, corpus: Dict[str, str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    aliases = REVERSE_ALIASES.get(value, [])
    for alias in aliases:
        target = norm_text(alias)
        for section, txt in corpus.items():
            idx = txt.find(target)
            if idx >= 0:
                snippet = txt[max(0, idx - 100): idx + min(len(target) + 100, len(txt) - idx)]
                return section, alias, snippet
    return None, None, None


def filename_match(value: str, raw_file: str, parsed: Dict[str, Any]) -> Tuple[bool, str]:
    v = norm_text(value)
    rf = norm_text(raw_file)
    if v and v in rf:
        return True, raw_file

    # exact typed token matches only
    exact_tokens = [
        parsed.get("fraction"),
        parsed.get("replicate"),
        parsed.get("temperature"),
        parsed.get("time"),
        parsed.get("tmt_channel"),
        parsed.get("silac_state"),
        parsed.get("acquisition_method"),
    ]
    for tok in exact_tokens:
        if tok is None:
            continue
        if norm_text(str(tok)) == v:
            return True, f"typed_token={tok}"

    # iTRAQ exact alias mapping only
    if parsed.get("itraq_channel") is not None:
        itraq_val = f"AC=MS:100262{int(parsed['itraq_channel']) - 110};NT=iTRAQ reagent {parsed['itraq_channel']}"
        if value == itraq_val:
            return True, f"typed_token=iTRAQ {parsed['itraq_channel']}"

    return False, ""


def varies_within_group(df: pd.DataFrame, group_col: str, target_col: str) -> bool:
    if group_col not in df.columns or target_col not in df.columns:
        return False
    if df[group_col].isna().all():
        return False
    for _, g in df.groupby(group_col, dropna=False):
        vals = unique_non_na(g[target_col])
        if len(vals) > 1:
            return True
    return False


def derive_cell_provenance(study: Study) -> List[ProvenanceRecord]:
    records: List[ProvenanceRecord] = []
    corpus = build_section_corpus(study)
    filename_parsed = {rf: parse_filename(rf) for rf in study.raw_files}

    df = study.sdrf.copy()
    raw_col = "Raw Data File" if "Raw Data File" in df.columns else None

    for col in df.columns:
        if col in {"ID", "PXD"}:
            continue
        meta = parse_sdrf_column(col)
        pxd_varies = len(unique_non_na(df[col])) > 1
        raw_varies = varies_within_group(df, raw_col, col) if raw_col else False

        for idx, row in df.iterrows():
            value = row[col]
            if is_na_like(value):
                continue
            value = str(value).strip()
            raw_file = str(row[raw_col]).strip() if raw_col and not is_missing(row[raw_col]) else None

            # 1) exact filename / token match
            if raw_file and raw_file in filename_parsed:
                ok, ev = filename_match(value, raw_file, filename_parsed[raw_file])
                if ok:
                    records.append(ProvenanceRecord(
                        pxd=study.pxd,
                        row_index=int(idx),
                        raw_file=raw_file,
                        column=col,
                        family=meta["family"],
                        base_name=meta["base_name"],
                        slot=meta["slot"],
                        value=value,
                        source_layer="filename",
                        source_section="filename",
                        evidence_strength="exact",
                        evidence=ev,
                        matched_alias="",
                        varies_within_pxd=pxd_varies,
                        varies_within_raw_file=raw_varies,
                    ))
                    continue

            # 2) exact text match in JSON sections or TXT
            sec, snippet = exact_in_text(value, corpus)
            if sec is not None:
                records.append(ProvenanceRecord(
                    pxd=study.pxd,
                    row_index=int(idx),
                    raw_file=raw_file,
                    column=col,
                    family=meta["family"],
                    base_name=meta["base_name"],
                    slot=meta["slot"],
                    value=value,
                    source_layer="text_exact",
                    source_section=sec,
                    evidence_strength="exact",
                    evidence=snippet,
                    matched_alias="",
                    varies_within_pxd=pxd_varies,
                    varies_within_raw_file=raw_varies,
                ))
                continue

            # 3) exact alias text match only from reverse map
            sec, alias, snippet = alias_in_text(value, corpus)
            if sec is not None:
                records.append(ProvenanceRecord(
                    pxd=study.pxd,
                    row_index=int(idx),
                    raw_file=raw_file,
                    column=col,
                    family=meta["family"],
                    base_name=meta["base_name"],
                    slot=meta["slot"],
                    value=value,
                    source_layer="text_alias",
                    source_section=sec,
                    evidence_strength="alias",
                    evidence=snippet,
                    matched_alias=alias or "",
                    varies_within_pxd=pxd_varies,
                    varies_within_raw_file=raw_varies,
                ))
                continue

            # 4) unresolved only; do not guess
            records.append(ProvenanceRecord(
                pxd=study.pxd,
                row_index=int(idx),
                raw_file=raw_file,
                column=col,
                family=meta["family"],
                base_name=meta["base_name"],
                slot=meta["slot"],
                value=value,
                source_layer="unresolved",
                source_section="unresolved",
                evidence_strength="unresolved",
                evidence="",
                matched_alias="",
                varies_within_pxd=pxd_varies,
                varies_within_raw_file=raw_varies,
            ))

    return records


# =========================
# 5. Pattern summaries (actual-info only)
# =========================

def build_pxd_field_values(studies: List[Study]) -> pd.DataFrame:
    rows = []
    for study in studies:
        df = study.sdrf
        for col in df.columns:
            if col in {"ID", "PXD"}:
                continue
            meta = parse_sdrf_column(col)
            vals = unique_non_na(df[col])
            for v in vals:
                rows.append({
                    "PXD": study.pxd,
                    "column": col,
                    "family": meta["family"],
                    "base_name": meta["base_name"],
                    "slot": meta["slot"],
                    "value": v,
                })
    return pd.DataFrame(rows)


def summarize_field_patterns(cell_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = cell_df.groupby(["column", "family", "base_name", "slot"], dropna=False)
    for (column, family, base_name, slot), g in grouped:
        src_counts = g["source_layer"].value_counts(dropna=False).to_dict()
        sec_counts = g["source_section"].value_counts(dropna=False).to_dict()
        evid_counts = g["evidence_strength"].value_counts(dropna=False).to_dict()
        unique_values = g["value"].nunique(dropna=False)
        pxd_count = g["pxd"].nunique(dropna=False)
        rows.append({
            "column": column,
            "family": family,
            "base_name": base_name,
            "slot": slot,
            "n_pxds": pxd_count,
            "n_cells": len(g),
            "n_unique_values": unique_values,
            "source_layer_counts": json.dumps(src_counts, ensure_ascii=False),
            "source_section_counts": json.dumps(sec_counts, ensure_ascii=False),
            "evidence_strength_counts": json.dumps(evid_counts, ensure_ascii=False),
        })
    return pd.DataFrame(rows).sort_values(["family", "base_name", "slot", "column"]).reset_index(drop=True)


def summarize_pxd_patterns(studies: List[Study], cell_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for study in studies:
        g = cell_df[cell_df["pxd"] == study.pxd].copy()
        src_counts = g["source_layer"].value_counts(dropna=False).to_dict()
        sec_counts = g["source_section"].value_counts(dropna=False).to_dict()
        family_counts = g["family"].value_counts(dropna=False).to_dict()
        rows.append({
            "PXD": study.pxd,
            "n_raw_files": len(study.raw_files),
            "n_sdrf_rows": len(study.sdrf),
            "n_sdrf_columns": len(study.sdrf.columns),
            "n_non_na_cells_profiled": len(g),
            "source_layer_counts": json.dumps(src_counts, ensure_ascii=False),
            "source_section_counts": json.dumps(sec_counts, ensure_ascii=False),
            "family_counts": json.dumps(family_counts, ensure_ascii=False),
        })
    return pd.DataFrame(rows).sort_values("PXD").reset_index(drop=True)


def build_pattern_report(studies: List[Study], cell_df: pd.DataFrame, field_df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "n_studies": len(studies),
        "n_profiled_cells": int(len(cell_df)),
        "n_unique_columns": int(field_df["column"].nunique() if len(field_df) else 0),
        "source_layer_counts": cell_df["source_layer"].value_counts(dropna=False).to_dict(),
        "source_section_counts": cell_df["source_section"].value_counts(dropna=False).to_dict(),
        "evidence_strength_counts": cell_df["evidence_strength"].value_counts(dropna=False).to_dict(),
        "family_counts": cell_df["family"].value_counts(dropna=False).to_dict(),
        "columns_by_source_majority": {},
        "unresolved_columns": [],
    }

    for col, g in cell_df.groupby("column", dropna=False):
        maj = g["source_layer"].value_counts(dropna=False)
        out["columns_by_source_majority"][col] = maj.index[0]
        if set(g["source_layer"].unique()) == {"unresolved"}:
            out["unresolved_columns"].append(col)

    return out


# =========================
# 6. Main
# =========================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="Path to harmonizing-the-data-of-your-data.zip")
    ap.add_argument("--out", required=True, help="Output directory")
    args = ap.parse_args()

    zip_path = Path(args.zip)
    out_dir = Path(args.out)
    safe_mkdir(out_dir)

    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP not found: {zip_path}")

    print(f"Loading studies from: {zip_path}")
    studies = load_training_studies(zip_path)
    print(f"Loaded studies: {len(studies)}")
    if not studies:
        raise RuntimeError("No training studies were loaded. Check zip structure / path.")

    print("Building PXD field/value inventory...")
    pxd_field_values = build_pxd_field_values(studies)

    print("Profiling cell provenance (exact-only, alias-only, unresolved)...")
    prov_records: List[ProvenanceRecord] = []
    for i, study in enumerate(studies, start=1):
        print(f"[{i}/{len(studies)}] {study.pxd}")
        prov_records.extend(derive_cell_provenance(study))

    cell_df = pd.DataFrame([asdict(r) for r in prov_records])
    field_summary_df = summarize_field_patterns(cell_df)
    pxd_summary_df = summarize_pxd_patterns(studies, cell_df)
    unresolved_df = cell_df[cell_df["source_layer"] == "unresolved"].copy()
    pattern_report = build_pattern_report(studies, cell_df, pxd_field_values)

    print("Writing outputs...")
    pxd_field_values.to_csv(out_dir / "pxd_field_values.tsv", sep="\t", index=False)
    cell_df.to_csv(out_dir / "cell_provenance.tsv", sep="\t", index=False)
    field_summary_df.to_csv(out_dir / "field_pattern_summary.tsv", sep="\t", index=False)
    pxd_summary_df.to_csv(out_dir / "pxd_pattern_summary.tsv", sep="\t", index=False)
    unresolved_df.to_csv(out_dir / "unresolved_values.tsv", sep="\t", index=False)
    with open(out_dir / "pattern_report.json", "w", encoding="utf-8") as f:
        json.dump(pattern_report, f, indent=2, ensure_ascii=False)

    print("Done.")
    print(f"Output dir: {out_dir}")
    print("Files:")
    for name in [
        "pxd_field_values.tsv",
        "cell_provenance.tsv",
        "field_pattern_summary.tsv",
        "pxd_pattern_summary.tsv",
        "unresolved_values.tsv",
        "pattern_report.json",
    ]:
        print(" -", out_dir / name)


if __name__ == "__main__":
    main()
