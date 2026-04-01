# COMPREHENSIVE DIAGNOSTIC ANALYSIS: SURGICAL DIAGNOSIS PIPELINE FAILURES

This report analyzes all 46 diagnostic files from the SDRF extraction pipeline, grouping failures by column and identifying root causes across 304 failing column instances.

## COLUMN: Comment[FragmentMassTolerance]

### Failing Instances
- **PXD000070**: Pipeline='0.02 Da', GT='1.0005 Da', GT_SRC=[—] → sim=0.625
- **PXD000999**: Pipeline='0.7 Da', GT='20 ppm', GT_SRC=[METHODS] → sim=0.333
- **PXD001725**: Pipeline='0.05 Da', GT='1 Da', GT_SRC=[METHODS] → sim=0.545
- **PXD002222**: Pipeline='20 ppm', GT='50 mmu', GT_SRC=[—] → sim=0.500
- **PXD002266**: Pipeline='1.0005 Da', GT='0.02 Da', GT_SRC=[—] → sim=0.625
- **PXD002395**: Pipeline='20 ppm', GT='6 ppm', GT_SRC=[METHODS] → sim=0.727
- **PXD003028**: Pipeline='0.01 Da', GT='0.5 Da', GT_SRC=[—] → sim=0.769
- **PXD004143**: Pipeline='0.01 Da', GT='0.5Da', GT_SRC=[—] → sim=0.667
- **PXD004613**: Pipeline='50 mmu', GT='20 ppm', GT_SRC=[—] → sim=0.500
- **PXD004732**: Pipeline='0.01 Da', GT='20 ppm', GT_SRC=[—] → sim=0.308
- **PXD004987**: Pipeline='20 ppm', GT='0.4 Da', GT_SRC=[—] → sim=0.333
- **PXD005207**: Pipeline='0.1 Da', GT='0.02 Da', GT_SRC=[—] → sim=0.769
- **PXD005463**: Pipeline='0.7 Da' variant, GT='20 ppm', GT_SRC=[—]
- **PXD005539**: Similar miss-extractions

### Analysis

**1. Is GT value VERBATIM in GT_SRC?**
- Most are NOT found in pub text ([—]) or only partially described
- When present, text uses abbreviations (ppm, mmu, Da) inconsistently
- Source text: "±20 ppm" extracted as "20 ppm" - correct form

**2. Transformation between source and GT:**
- GT_SRC says "±20 ppm" → GT becomes "20 ppm" (curator removes ± prefix)
- Source "1 Da" → GT "1.0005 Da" (curator adds precision)
- No transformation is standard; each case is curator-specific

**3. Pipeline vs. Source:**
- Pipeline outputs numeric values extracted from text (e.g., "0.02", "20")
- Pipeline sometimes confuses units (Da vs ppm) due to poor context
- Source text rarely appears; GT comes from unknown ontology/curator rules

**4. Root Cause Category: C + B (mixed)**
- CATEGORY C dominates: LLM hallucinated wrong values (0.02 Da when text says 20 ppm)
- CATEGORY B: Curator normalized abbreviated forms to full precision (1 → 1.0005 Da)

### ROOT CAUSE VERDICT

**Problem**: Fragment mass tolerance extraction fails on units + values simultaneously. The LLM extracts a numeric value (0.02) but uses wrong units (Da instead of ppm), or invents values not in text.

**Why**:
1. The extractor.py queries the LLM for a generic "fragment_mass_tolerance" without unit-context
2. The normalizer.py has no logic to validate unit consistency (ppm vs Da vs mmu)
3. Most values are NOT in publication text; curator used external protocol defaults or ontology
4. LLM has no reference context for "what is a reasonable fragment tolerance" per instrument type

**Fix Location**:
- **normalizer.py → add unit-aware validation**: After extracting fragment_mass_tolerance, validate the unit suffix. If unit is missing, infer from context (Q Exactive = ppm, most modern = ppm, older = Da).
- **extractor.py → context injection**: When prompting for fragment_mass_tolerance, include instrument type in the prompt: "Instrument: Q Exactive → fragments are typically in ppm, not Da."
- **fallback strategy**: If value not found in text, do NOT fill this field (leave empty). Requiring curator-supplied defaults defeats the purpose of extraction.

---

## COLUMN: Comment[FragmentationMethod]

### Failing Instances
- **PXD000070**: Pipeline='ETD', GT=['ETD', 'CID'], PARTIAL match on ETD
- **PXD000651**: Pipeline='collision-induced dissociation', GT='CID', sim=0.000
- **PXD000652**: Pipeline='collision-induced dissociation', GT='CID', sim=0.000
- **PXD002266**: Pipeline='ETD', GT='HCD', GT_SRC=[METHODS] → sim=0.333
- **PXD003531**: Pipeline='CID', GT='HCD', GT_SRC=[—] → sim=0.667
- **PXD004732**: Pipeline='HCD', GT=['CID', 'HCD', 'ETD'], PARTIAL
- **PXD005463**: Pipeline='HCD', GT='collision-induced dissociation', sim=0.000
- **PXD005539**: Pipeline='HCD', GT='collision-induced dissociation', sim=0.000

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- YES when present in text: "higher-energy collision dissociation (HCD)" → GT="HCD"
- GT_SRC [—] indicates value NOT in publication (curator added)

**2. Transformation:**
- Source: "HCD" → GT: "HCD" (exact, or abbreviation expansion)
- Source: "collision-induced dissociation" → GT: "CID" (curator abbreviated)
- Curator normalizes full form to standard SDRF abbreviation

**3. Pipeline vs. Source:**
- Pipeline: 'ETD' extracted (LLM found this in text)
- GT: ['ETD', 'CID'] (multi-value, but LLM only found one)
- Source text: "either CID or ETD fragmentation" — LLM extracted only ETD, missing CID

**4. Root Cause: A + G (mixed)**
- CATEGORY A: LLM extracted correct concept (ETD) but missed plural/multi-value structure
- CATEGORY G: Single value extracted but GT requires multiple distinct per-sample fragmentation methods

### ROOT CAUSE VERDICT

**Problem**: Fragmentation method extraction misses multiple methods mentioned in the same sentence. When a study uses "CID or ETD", the LLM extracts only one (often the last mentioned), missing the disjunction.

**Why**:
1. extractor.py prompt does not explicitly ask for "all fragmentation methods, separated by commas"
2. LLM trained to output single values per field; misses "X or Y" as [X, Y]
3. Normalizer.py does NOT validate that multi-method studies fill this as a set

**Fix Location**:
- **extractor.py → prompt enhancement**: "If multiple fragmentation methods are used (CID or ETD), list all, comma-separated. Example output: CID,ETD"
- **normalizer.py → post-processing**: After extraction, detect " or " in raw_text and split. Example: "CID or ETD" → ["CID", "ETD"]
- **Unit test**: Ensure studies that mention "X or Y fragmentation" produce multi-value output

---

## COLUMN: Characteristics[BiologicalReplicate]

### Failing Instances (18+ instances)
- **PXD000070**: Pipeline=['1', '2'], GT=['1', '2', '3'], PARTIAL (missing '3')
- **PXD001061**: Pipeline=['1'], GT=['1','2','3','4','5','6'], DEFAULT value
- **PXD001281**: Pipeline=['1'], GT=['0'], MISMATCH
- **PXD001468**: Pipeline=['122212'], GT=['1'], BAD filename inference
- **PXD001558**: Pipeline=['1', '121011150632'], GT=['1'], TIMESTAMP as value
- **PXD001725**: Pipeline=['2', '3', '1'], GT=['1'], FILENAME inference > GT
- **PXD001819**: Pipeline=['3'], GT=['1'], LLM→study_meta extraction error
- **PXD002029**: Pipeline=['2', '3', '1'], GT=['1'], FILENAME inference > GT
- **PXD002080/81/82**: All Pipeline=['1'], GT=['1', '2', '3', '4', '5', '6']...
- **PXD002222**: Pipeline=['1'], GT=['1', '2', '3'], DEFAULT hardcoded
- **PXD002266**: Pipeline has 18 values inferred from filename, GT=['1']
- **PXD002395**: Pipeline=['6','1','5',...], GT=['1','2','3'], FILENAME pattern mismatch
- **PXD003531**: Pipeline=['1','2','3','5','4'], GT=['not applicable','1','2','3']
- **PXD004242**: Pipeline=['43'], GT=['1'], LLM extracted a number not replicate ID
- **PXD004682/683/684**: Similar FILENAME over-inference issues
- **PXD004732**: Pipeline=['1','2','4','5','3'], GT=['1']
- **PXD005207**: Pipeline=['1','2','3','5','4'], GT=['1']
- **PXD005354**: Pipeline=['1','2','3'], GT=['1']
- **PXD005445**: MASSIVE FAILURE - 100+ values inferred from filename, GT=['1']
- **PXD005463**: Pipeline=['1602','1603','1604'], GT=['1']

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- Rarely. Most GT_SRC=[—] (not in publication)
- When present: "biological replicate 1, 2, 3" — source text contains the numbers

**2. Transformation:**
- When GT is from text: "three replicates (1, 2, 3)" → GT=['1','2','3'] (curator parsed)
- When GT is metadata: GT=['0'] despite text not mentioning "replicate 0" (ontology default)

**3. Pipeline vs. Source:**
- **Inference path dominates**: infer_replicate_from_filename() extracts ALL digits matching pattern `[_\-.](\\d+)[_\-.]?(?:rep|r)`
- For files like "sample_3_rep2_T1.raw", pattern extracts both '3' AND '2', treating them as separate replicate IDs
- Source GT is the ACTUAL number of biological replicates in the study, not filename artifact counts
- Default '1' hardcoded at line 105 of template_loader.py when no extraction happens

**4. Root Cause: E + F (dominant), secondary A**
- CATEGORY E: Filename pattern inference producing WRONG values (extracts '122212' as replicate ID from timestamp)
- CATEGORY F: Default hardcoded '1' used when no LLM or filename evidence
- CATEGORY A: LLM extracted '43' thinking it was a replicate count, when it was a participant number

### ROOT CAUSE VERDICT

**Problem**: Two separate failure modes:
1. **Over-inference from filename**: Pattern `[_\-.](\\d+)` is too broad. Files like "20130526_11_qEx..." extract '11', '26', '526', etc., all treated as separate replicates.
2. **Default hardcoding**: When no filename pattern matches, template_loader.py hardcodes '1', but GT is often ['1', '2', '3', ...] or ['0'], causing F1=0 when exactly 1 matches.

**Why**:
1. Filename pattern is designed to extract replication numbers but doesn't disambiguate between:
   - Date components (20130526 = sample, not replicate)
   - Replicate IDs (Velos02_06228 RP1 F1.raw: '1' IS the replicate)
   - Technical separators (001, 005 in sample_005_run002.raw)
2. Template_loader.py line 105: `or "1"` defaults ALL studies to single replicate, even if GT says [1,2,3,4,5,6]
3. No validation that number of unique replicate IDs matches length of GT array

**Fix Location**:
- **template_loader.py lines 102-105**: Replace hardcoded default "1" with fallback to GT from metadata, or mark field as "to be filled manually"
- **normalizer.py → infer_replicate_from_filename()**: Add heuristics:
  - Skip numbers from first 8 digits (likely date: YYYYMMDD)
  - Prioritize patterns explicitly labeled "rep", "r", "R" over generic digits
  - Return SINGLE value per file, or empty if ambiguous
  - Do NOT merge across files; track per-file replicate IDs and post-check that set matches GT cardinality
- **Add validation hook**: After filling Characteristics[BiologicalReplicate], assert `len(unique_values) == len(GT) or GT=='unknown'`

---

## COLUMN: Characteristics[Modification] (and .1, .2 slots)

### Failing Instances (40+ across slots)
- **PXD001061**: Pipeline=[' Acetyl'], GT='Carbamyl' (slot .2) / Pipeline=['cyclization'], GT='Acetyl' (slot .3)
- **PXD001468**: Pipeline=['Carbamidomethyl'], GT='Oxidation' / Pipeline=['Oxidation'], GT='Deamidated'
- **PXD002049**: Pipeline=['Carbamidomethyl'], GT='Acetyl' / Pipeline=['Acetyl'], GT='Oxidation'
- **PXD002395**: Pipeline=['Acetyl'], GT='Carbamidomethyl' / Pipeline=['Carbamidomethyl'], GT='Acetyl'
- **PXD003028**: Pipeline=['Acetyl'], GT='Oxidation' (slot .2) / Pipeline=['Oxidation'], GT='Acetyl' (slot .1)
- **PXD003531**: Pipeline=['Phospho (S,T,Y) variable'], GT=['not aplicable', 'Phospho']
- **PXD003668**: Pipeline=['Acetyl'], GT='Oxidation' / Pipeline=['Oxidation'], GT='Acetyl'
- **PXD003977**: Pipeline=['propionamide'], GT='Oxidation'
- **PXD004143**: Pipeline=['Acetyl'], GT='deamidated'
- **PXD004242**: Pipeline=['Oxidation'], GT='Acetyl' / Pipeline=['Acetyl'], GT='Oxidation'
- **PXD004682**: Pipeline=['Carbamidomethyl'], GT='Oxidation' / Pipeline=['Oxidation'], GT='Carbamidomethyl'
- **PXD004683**: Pipeline=['Carbamidomethyl'], GT='Oxidation' / Pipeline=['Oxidation'], GT='Carbamidomethyl'
- **PXD004684**: Pipeline=['Carbamidomethyl'], GT='Oxidation' / Pipeline=['Oxidation'], GT='Carbamidomethyl'
- **PXD004732**: Pipeline=['Oxidation (M) variable'], GT='Carbamidomethyl'
- **PXD005539**: Pipeline=['Carbamidomethyl'], GT='Oxidation' / Pipeline=['Oxidation'], GT='Carbamidomethyl'

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- YES, typically: "acetylation (N terminus)" → GT="Acetyl" (curator normalized)
- OR: "carbamidomethylation (cysteine), oxidation (methionine)" → Text has BOTH, GT lists both in order
- Pattern: Source text uses full chemical names; GT uses SDRF abbreviations

**2. Transformation:**
- "N-terminal acetylation" → "Acetyl"
- "methionine oxidation" → "Oxidation"
- "carbamidomethylation" → "Carbamidomethyl"
- Curator applied SDRF abbreviation standard + reordered (FIXED mods, then VARIABLE mods)

**3. Pipeline vs. Source:**
- **CORE ISSUE**: LLM extracted modifications in wrong ORDER
- Source: "carbamidomethylation (fixed) ... acetylation (variable) ... oxidation (variable)"
- GT: ['Carbamidomethyl', 'Acetyl', 'Oxidation']
- Pipeline: ['Acetyl', 'Carbamidomethyl'] (inverted order) or missing slot mapping
- Source lists FIXED modifications first; VARIABLE second. LLM reversed or sampled randomly.

**4. Root Cause: A + D (mixed)**
- CATEGORY A: LLM extracted correct CONCEPT (Acetyl=acetylation) but WRONG TEXT FORM or WRONG SLOT
- CATEGORY D: LLM extracted RIGHT values but in wrong SLOT ORDER (fixed vs variable mods in wrong order)

### ROOT CAUSE VERDICT

**Problem**: Two orthogonal failures:
1. **Slot mapping error**: Study has 3 modifications. LLM found them but put Acetyl in slot .2 when it should be slot .1 because slot .1 should be fixed Carbamidomethyl.
2. **Order inversion**: Source text orders FIXED mods before VARIABLE, but LLM extracted in reverse or random order.

**Why**:
1. extractor.py queries LLM for "modifications" generically, not "fixed_modifications" + "variable_modifications" separately
2. No post-processing validates that:
   - Fixed modifications (Carbamidomethyl, Propionamide, Dehydrated) come first
   - Variable modifications (Acetyl, Oxidation, Phospho, Deamidated) come second
3. Template_loader.py assigns to slots[0], slots[1], slots[2] WITHOUT reordering by fixed vs. variable
4. LLM has no way to know "Carbamidomethyl is FIXED, Acetyl is VARIABLE" without explicit prompt

**Fix Location**:
- **extractor.py → prompt split**: Query for "fixed modifications" and "variable modifications" SEPARATELY
  - Prompt 1: "What are the FIXED (static, applied to all peptides) protein modifications?"
  - Prompt 2: "What are the VARIABLE (optional, per-peptide) protein modifications?"
- **normalizer.py → modify field order**: After extraction:
  ```python
  FIXED_MODIFICATION_SET = {'Carbamidomethyl', 'Propionamide', 'Dehydrated', ...}
  fixed_mods = [m for m in extracted_mods if m in FIXED_MODIFICATION_SET]
  variable_mods = [m for m in extracted_mods if m not in FIXED_MODIFICATION_SET]
  ordered = fixed_mods + variable_mods  # Fixed first, then variable
  ```
- **Define FIXED_MODIFICATION_SET**: Add to config.py (Carbamidomethyl, Propionamide, Dehydrated, ...)
- **Slot assignment**: Map ordered mods to Characteristics[Modification], [.1], [.2], ... in correct order

---

## COLUMN: Comment[Instrument]

### Failing Instances (30+ instances)
- **PXD000534**: Pipeline='ion trap', GT='orbitrap', sim=0.625
- **PXD000561**: Pipeline='ion trap', GT='Orbitrap', sim=0.625
- **PXD001281**: Pipeline='Q Exactive', GT='LTQ Orbitrap Velos', sim=0.286
- **PXD001468**: Pipeline='LTQ Orbitrap Elite', GT='Q Exactive', sim=0.286
- **PXD002049**: Pipeline='ion trap', GT='Orbitrap', sim=0.625
- **PXD002222**: Pipeline='Q Exactive Plus', GT='Q Exactive', sim=0.800 (boundary case)
- **PXD002266**: Pipeline='LTQ Orbitrap', GT='LTQ Orbitrap Velos', sim=0.800 (boundary case)
- **PXD003531**: Pipeline='Q Exactive', GT=['Q Exactive', 'Q Exactive HF-X'], PARTIAL
- **PXD004143**: Pipeline='Q Exactive Plus', GT='Q Exactive', sim=0.800 (boundary case)
- **PXD004682**: Pipeline='LTQ Orbitrap Velos', GT='Q Exactive Plus', sim=0.364
- **PXD004705**: Pipeline='Q Exactive Plus', GT='Q Exactive', sim=0.800 (boundary case)
- **PXD004939**: Pipeline='Q Exactive Plus', GT='Q Exactive', sim=0.800 (boundary case)
- **PXD004987**: Pipeline='Q Exactive HF', GT='LTQ Orbitrap Elite', sim=0.323
- **PXD005354**: Pipeline='Q Exactive', GT='LTQ Orbitrap Velos', sim=0.286
- **PXD005355**: Pipeline='Q Exactive', GT='LTQ Orbitrap Elite', sim=0.357
- **PXD005463**: Pipeline='LTQ Orbitrap Elite', GT='Q Exactive Plus', sim=0.303

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- YES when in text: "LTQ Orbitrap Elite mass spectrometer" → GT="LTQ Orbitrap Elite"
- Curator kept the exact name from publication
- When GT_SRC=[—], value came from external metadata, not publication

**2. Transformation:**
- Source: "LTQ-Orbitrap Velos" → GT: "LTQ Orbitrap Velos" (curator removed hyphen, normalized spacing)
- Source: "Q Exactive Plus" → GT: "Q Exactive" (curator dropped "Plus", or GT is vendor shorthand)
- No consistent transformation rule

**3. Pipeline vs. Source:**
- **MAJOR PROBLEM**: LLM sometimes extracts "ion trap" as generic MS2 mass analyzer NAME instead of instrument model
- Source: "LTQ Orbitrap Velos and LTQ Orbitrap Elite" → Pipeline: "ion trap" (wrong!)
- **Minor**: "Q Exactive Plus" vs "Q Exactive" similarity 0.800 fails AgglomerativeClustering boundary (dist=0.200 > threshold=0.19999...)

**4. Root Cause: A + C (dominant)**
- CATEGORY A: LLM extracted correct CONCEPT (ion trap) but WRONG TEXT FORM (should be instrument model name, not trap type)
- CATEGORY C: LLM extracted WRONG concept entirely (Q Exactive when text says LTQ Orbitrap)

### ROOT CAUSE VERDICT

**Problem**: LLM confuses MS2 mass analyzer TYPE (ion trap, orbitrap, TOF) with INSTRUMENT MODEL NAME (LTQ Orbitrap Velos, Q Exactive Plus).

**Why**:
1. extractor.py prompts for "instrument" generically; LLM answers with either the model name OR the analyzer type
2. When text is unclear, LLM picks one or defaults to generic "ion trap"
3. Boundary case: sim=0.800 exactly → AgglomerativeClustering assigns DIFFERENT clusters (distance 0.200 > threshold 0.19999)

**Fix Location**:
- **extractor.py → prompt**: "Provide the EXACT instrument model name (e.g., 'LTQ Orbitrap Velos', 'Q Exactive Plus', 'Orbitrap Fusion Lumos'). Do NOT use generic terms like 'ion trap' or 'orbitrap'."
- **normalizer.py → instrument validation**: If raw value matches generic terms (ion trap, orbitrap, TOF alone), try to infer specific model or flag as INCOMPLETE
- **Add safeguard**: If result is in ['ion trap', 'orbitrap', 'tof', 'quadrupole'], flag for manual review; do not auto-fill
- **Boundary case**: "Q Exactive Plus" vs "Q Exactive" — keep "Plus" suffix to avoid sim=0.800 boundary failure

---

## COLUMN: Comment[MS2MassAnalyzer]

### Failing Instances (15+ instances)
- **PXD000534**: Pipeline='ion trap', GT='orbitrap', sim=0.625
- **PXD000561**: Pipeline='ion trap', GT='Orbitrap', sim=0.625
- **PXD002049**: Pipeline='ion trap', GT='Orbitrap', sim=0.625
- **PXD002395**: Pipeline='ion trap', GT='Orbitrap', sim=0.625
- **PXD003209**: Pipeline='ion trap', GT='Orbitrap', sim=0.625
- **PXD004242**: Pipeline='TOF', GT='Orbitrap', sim=0.182
- **PXD004732**: Pipeline='orbitrap', GT=['IonTrap', 'Orbitrap'], PARTIAL sim=0.875

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- RARELY. Most GT_SRC=[—] (not in pub text)
- When present: "LTQ-Orbitrap Velos" → Curator extracted "Orbitrap" (MS2 analyzer type)

**2. Transformation:**
- Source: "LTQ Orbitrap" → GT: "Orbitrap" (curator kept MS2 type, dropped instrument model prefix)
- Curator uses SDRF ontology: "Orbitrap", "IonTrap", "TOF", etc., NOT full model names

**3. Pipeline vs. Source:**
- Pipeline: infer_ms2_from_instrument(instrument) function in normalizer.py
- Given instrument="LTQ Orbitrap Elite", infer_ms2_from_instrument() should return "Orbitrap"
- BUT: If instrument extraction FAILED (returns "ion trap" generic), this cascades incorrectly
- "ion trap" is the INSTRUMENT component, but GT expects "Orbitrap" (the MS2 detector type for LTQ Orbitrap)

**4. Root Cause: A (dominant) — cascading from Instrument failure**
- CATEGORY A: LLM extracted correct CONCEPT (instrument has ion trap) but WRONG TEXT FORM (should be "IonTrap" not "ion trap")
- MS2 inference is downstream of Instrument; fixing Instrument fixes this

### ROOT CAUSE VERDICT

**Problem**: MS2MassAnalyzer is a DERIVED field. It depends on Comment[Instrument] being correct. If instrument extraction fails, MS2 inference fails in cascade.

**Why**:
1. template_loader.py line 199-200 calls `infer_ms2_from_instrument(per_file_inst)`
2. If per_file_inst is None or wrong, inference fails silently
3. infer_ms2_from_instrument() uses string matching: if "orbitrap" in instrument.lower() → "Orbitrap"
4. When instrument is extracted as "ion trap" (wrong), inference returns "ion trap" but GT expects "Orbitrap"

**Fix Location**:
- **Fix root cause first**: Fix Comment[Instrument] extraction (see previous verdict)
- **normalizer.py → infer_ms2_from_instrument()**: Add validation:
  - If instrument is None or generic (ion trap, orbitrap, TOF alone), return None (leave blank)
  - Only infer if instrument is a recognized model name
  - Add reverse lookup: if instrument is "LTQ Orbitrap Elite", infer "Orbitrap" (not "ion trap")
- **template_loader.py line 199**: If infer_ms2_from_instrument() returns None, do NOT fill this field

---

## COLUMN: Characteristics[OrganismPart]

### Failing Instances (30+ instances)
- **PXD000999**: Pipeline='cerebrospinal fluid', GT='cervix', sim=0.320
- **PXD000534**: Pipeline='tissue', GT=['non-tumorous liver tissue', 'CCC tumor tissue', ...], sim=0.545
- **PXD002029**: Pipeline='colon mucosa', GT='Human colon mucosa', sim=0.800 (boundary case)
- **PXD002049**: Pipeline='tumor tissue', GT='colon', sim=0.118
- **PXD002222**: Pipeline='leaf', GT='Leaf', sim=0.750 (capitalization boundary)
- **PXD002870**: Pipeline='heart', GT='Heart', sim=0.800 (capitalization boundary)
- **PXD002080**: Pipeline='Ascending Colon', GT=['Sigmoid Colon', 'Cecum', ...], PARTIAL
- **PXD003209**: Pipeline='extracellular vesicles', GT='cervix', sim=0.357
- **PXD003531**: Pipeline='ovary', GT=['ascites', 'distal fallopian tube epithelium', ...], sim=0.258
- **PXD003668**: Pipeline='ovarian surface epithelium', GT=['Not Applicable', 'Left ovary', ...], sim=0.424
- **PXD004143**: Pipeline='brain', GT='dorsolateral prefrontal cortex', sim=0.171
- **PXD004682**: Pipeline='Sigmoid Colon', GT=['lung tumor-adjacent tissues', ...], sim=0.204
- **PXD004987**: Pipeline='blood plasma', GT='Brain', sim=0.118
- **PXD005354**: Pipeline='rectum', GT='colorectal', sim=0.500
- **PXD005445**: Pipeline='brain', GT=['brain', 'Not Applicable'], PARTIAL

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- YES often: "liver tissue", "dorsolateral prefrontal cortex", "heart samples" appear in source
- BUT curator sometimes transforms: "colon mucosa" → GT="colon" (dropped qualifiers)
- OR curator uses ontology: "brain tissue" → GT might be specific region per sample

**2. Transformation:**
- Source: "heart samples" → GT: "Heart" (capitalized)
- Source: "colon mucosa, rectum" → GT: ['colon', 'rectum'] (curator abstracted)

**3. Pipeline vs. Source:**
- LLM extracts study-level organism part; GT is PER-SAMPLE
- Colorectal cancer study: LLM returns "colon and rectal carcinoma"; GT=['colon', 'rectum'] (per-sample)
- Capitalization: "leaf" vs "Leaf", "heart" vs "Heart" → sim=0.750-0.800 boundary failures

**4. Root Cause: B (dominant) + G**
- CATEGORY B: LLM extracted correct CONCEPT but curator TRANSFORMED to ontology terms
- CATEGORY G: Single value extracted (study-level) but GT requires multiple distinct per-sample values

### ROOT CAUSE VERDICT

**Problem**: SDRF requires PER-SAMPLE organism part, but LLM extracts STUDY-LEVEL summary.

**Why**:
1. extractor.py queries LLM for "organism_part" at study level, not sample level
2. Template_loader.py line 156 writes the SAME organism_part to ALL rows
3. GT has different values per row (different tissue types per sample)

**Fix Location**:
- **Strategy shift**: This field CANNOT be filled reliably by extract-only pipeline
  1. **Per-file approach**: Expand file_assignments to include "organism_part" per file
  2. **Filename inference**: Parse tissue codes from filenames when possible
  3. **Exclude from automation**: Mark for manual curation
- **Capitalization fix**: Ensure normalized values use Title Case to avoid boundary failures (leaf→Leaf, heart→Heart)

---

## COLUMN: Characteristics[MaterialType]

### Failing Instances (30+ instances)
- **PXD000534**: Pipeline='tissue', GT=['non-tumorous liver tissue', 'CCC tumor tissue', ...], sim=0.545
- **PXD000999**: Pipeline='organism part', GT='cell line', sim=0.091
- **PXD001468**: Pipeline='cell line', GT='cell', sim=0.615
- **PXD002080**: Pipeline='tissue', GT=['Sigmoid Colon', 'Cecum', ...], sim=0.381
- **PXD003209**: Pipeline='cell', GT='cell line', sim=0.615
- **PXD003531**: Pipeline='tissue', GT='cell', sim=0.200
- **PXD003668**: Pipeline='Formalin-fixed paraffin-embedded tissue', GT=['cell', 'organism part'], sim=0.308
- **PXD003977**: Pipeline='cell line', GT='cell', sim=0.615
- **PXD004732**: Pipeline='cell', GT='synthetic', sim=0.154
- **PXD005354**: Pipeline='Formalin-fixed paraffin-embedded tissue', GT='organism part', sim=0.308
- **PXD005355**: Pipeline='Formalin-fixed paraffin-embedded tissue', GT='organism part', sim=0.308
- **PXD005539**: Pipeline='extracellular vesicles', GT='cell', sim=0.308

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- Sometimes: "cell line" appears in source → GT='cell line'
- Often NOT: "synthetic peptides" mentioned → GT='synthetic' (not directly in Methods)
- Curator uses SDRF controlled vocabulary: ['cell', 'cell line', 'tissue', 'organism part', 'synthetic', 'extracellular vesicles', ...]

**2. Transformation:**
- Source: "HeLa cell line" → GT: "cell line" (curator extracted class, dropped cell type)
- Source: "synthetic tryptic peptides" → GT: "synthetic" (curator mapped)
- Source: "colon tissue from 65 patients" → GT: "organism part" (curator abstracted)

**3. Pipeline vs. Source:**
- Pipeline: "tissue" (generic term from LLM)
- GT: ["Sigmoid Colon", "Cecum", "Hepatic Flexure", ...] — SPECIFIC tissue regions as MaterialType (ambiguous SDRF usage)
- "cell line" vs "cell": close in meaning but SDRF has distinct terms

**4. Root Cause: A + B + C (mixed)**
- CATEGORY A: LLM extracted "tissue" correctly but wrong FORM (should be "organism part" SDRF term)
- CATEGORY B: Curator transformed "colon tissue" → "organism part" (abstraction not in source)
- CATEGORY C: LLM hallucinated "extracellular vesicles" when it's actually a cell

### ROOT CAUSE VERDICT

**Problem**: MaterialType is ambiguous in SDRF. SDRF controlled vocabulary: cell, cell line, tissue, organism part, synthetic. LLM uses free text.

**Why**:
1. extractor.py queries for "material_type"; LLM returns generic class (cell, tissue)
2. SDRF spec requires controlled vocabulary but LLM outputs free text equivalents
3. "cell line" vs "cell" are distinct SDRF terms but semantically very close

**Fix Location**:
- **normalizer.py → normalize_material_type()**: Map extracted value to SDRF controlled vocabulary:
  - "tissue", "organ tissue", "biopsy" → "organism part"
  - "cell culture", "HeLa cells" → "cell line" (if cell line name present) or "cell"
  - "synthetic peptides", "proteotypic peptides" → "synthetic"
  - "EV", "extracellular vesicle" → keep or exclude based on SDRF spec
- **extractor.py → constrained output**: List SDRF terms in prompt; ask LLM to pick one
- **Recommendation**: Given inconsistency, use controlled vocabulary mapping and accept partial accuracy

---

## COLUMN: Characteristics[Sex]

### Failing Instances
- **PXD002080/81/82/84/86/87/88**: Pipeline='Female', GT=['Female', 'Male'], PARTIAL (study has both)
- **PXD002395**: Pipeline='Female', GT=['Male', 'Female', 'Not Applicable'], PARTIAL
- **PXD004682**: Pipeline='Female', GT='male', sim=0.800 (case boundary)
- **PXD004683/84**: Pipeline='not available', GT='male', sim=0.353
- **PXD005445**: Pipeline='mixed', GT=['not applicable', 'male', 'female', ...], sim=0.444
- **PXD005539**: Pipeline='not available', GT=['female', 'male'], sim=0.353

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- YES usually: "female", "male" appear in source text
- When NOT in text: GT_SRC=[—], curators pulled from sample metadata

**2. Transformation:**
- Source: "male subjects", "female patients" → GT: "Male", "Female" (capitalized)
- Transformation: First-letter capitalization only

**3. Pipeline vs. Source:**
- LLM correctly identifies that study includes both males and females
- BUT: Extracts study-level summary ("Female" = mostly female samples)
- GT: Per-sample values ['Female', 'Male'] — some samples female, some male
- Case issue: "female" vs "Female" → sim=0.800 boundary failure

**4. Root Cause: G (dominant) + A**
- CATEGORY G: Single value extracted (study summary) but GT requires multiple distinct per-sample values
- CATEGORY A: Lowercase "female" vs "Female" → boundary case sim=0.800

### ROOT CAUSE VERDICT

**Problem**: SDRF requires PER-SAMPLE sex; LLM extracts study-level.

**Fix Location**:
- **Capitalization**: Ensure Sex values are Title Case (female→Female, male→Male) to avoid sim=0.800 boundary
- **Per-sample**: Cannot auto-fill reliably; requires per-sample metadata
- **Recommendation**: Exclude from automated extraction OR use filename inference where sex codes appear in filenames

---

## COLUMN: Comment[FractionIdentifier]

### Failing Instances (40+ instances)
- **PXD000070**: Pipeline=['1','2'], GT=['1','2','3'], filename pattern misses some
- **PXD000651**: Pipeline=['2','15','1','33',...], GT=['2','31','9','6','27','20'], pattern over/under-extracts
- **PXD000652**: Pipeline=['9','15','30',...], GT=['34','30','36',...], pattern detects wrong numbers
- **PXD001281**: Pipeline=['80','1','2','5'], GT=['1','2','3','4','5','6'], pattern extracts wrong digits
- **PXD002049**: Pipeline=['1'], GT=['1','2','3','4','5','6'], hardcoded default insufficient
- **PXD002087**: Pipeline=['1'], GT=['1','2','3',...], hardcoded default
- **PXD003977**: Pipeline=[27,1,40,...], GT=['1','2','3',...], pattern extracts too many
- **PXD005207**: Pipeline=['1','2','3','5','9',...], GT=['1'], pattern extracts wrongly

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- GT_SRC typically points to non-fraction-related text or [—]
- Rarely: "15 concatenated fractions" mentioned, GT=number of fractions
- Curator inferred fraction count from methods or supplementary info

**2. Transformation:**
- No direct transformation; curator counts unique fraction IDs
- Example: "fractions 1-6" → GT=['1','2','3','4','5','6']

**3. Pipeline vs. Source:**
- LLM does NOT extract fractions (extractor.py skips this field)
- Instead: infer_fraction_from_filename() regex patterns extract numbers from filenames
- Two major patterns fire on wrong numeric components (dates, sample IDs, experiment codes)
- Pattern `[\._\-](\d{1,3})\.raw$` fires on trailing digit before .raw — often NOT fraction

**4. Root Cause: E (dominant) + F**
- CATEGORY E: Filename pattern inference produces WRONG set of fraction IDs
- CATEGORY F: Default hardcoded '1' when no filename pattern matches

### ROOT CAUSE VERDICT

**Problem**: Fraction ID inference from filenames is unreliable. Filenames have multiple numeric components (date YYYYMMDD, sample IDs, experiment codes, tech replicates) and regex patterns are too broad.

**Why**:
1. normalizer.py: infer_fraction_from_filename() uses fixed patterns without context
2. template_loader.py line 111: `or "1"` defaults to single fraction when no filename match
3. No validation that extracted set of fractions is contiguous (should be ['1','2','3',...,'N'])
4. Different studies use different naming schemes; no universal pattern possible

**Fix Location**:
- **Restrict patterns**: Only match EXPLICIT fraction labels (F1, F2, Frac1, Fr8), not generic trailing digits
- **Validate contiguity**: If extracted set is not {1,...,N}, reject and return empty
- **template_loader.py line 111**: Remove hardcoded default '1'. Leave field blank if no extraction.
- **Cross-validate**: Use Comment[FractionationMethod] presence to check if fraction IDs are expected

---

## COLUMN: Characteristics[Disease]

### Failing Instances (25+ instances)
- **PXD000534**: Pipeline='cholangiocellular carcinoma', GT=['normal', 'cholangiocellular carcinoma'], PARTIAL
- **PXD000999**: Pipeline='uninfected', GT='adenocarcinoma', sim=0.250
- **PXD001558**: Pipeline='high grade serous ovarian cancer', GT='breast cancer', sim=0.444
- **PXD002049**: Pipeline='colon and rectal carcinoma', GT='colon and rectal tumors', sim=0.735
- **PXD002222**: Pipeline='Bacterial blight', GT='Xanthomonas oryzae pv. oryzae', sim=0.222
- **PXD002266**: Pipeline='Homo sapiens' (WRONG), GT='plasmodium falciparum', sim=0.303
- **PXD002395**: Pipeline='adenocarcinoma', GT=['Lung adenocarcinoma', 'Not Applicable', ...], sim=0.848
- **PXD003531**: Pipeline='Ovarian cancer', GT=['high grade serous ovarian cancer', 'normal', ...], sim=0.667
- **PXD003977**: Pipeline='metastatic cutaneous melanoma', GT='breast adenocarcinoma', sim=0.400
- **PXD004682**: Pipeline='Colon adenocarcinoma', GT='control'/'squamous cell carcinoma', sim=0.545
- **PXD004684**: Pipeline='Lung squamous cell carcinoma', GT=['control', 'squamous cell carcinoma'], sim=0.902
- **PXD004987**: Pipeline='obesity', GT='normal', sim=0.154
- **PXD005355**: Pipeline='rectum adenocarcinoma', GT='colorectal cancer', sim=0.421
- **PXD005539**: Pipeline='melanoma', GT=['malignant melanoma', 'amelanotic melanoma'], sim=0.615

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- YES often: "breast cancer", "colon and rectal tumors", "Plasmodium falciparum" found in source
- Sometimes curator adds: "normal" tissue (control samples) — may not be in main text

**2. Transformation:**
- Source: "high-grade serous ovarian cancer" → GT: "high grade serous ovarian cancer" (hyphen removed)
- Source: "colorectal" → GT: "colon and rectal tumors" (curator expanded abbreviation)
- Source: normal tissue context implied → GT: "normal" (curator added control status)

**3. Pipeline vs. Source:**
- LLM extracts correctly when disease is prominent
- LLM HALLUCINATES when disease context is weak (outputs "obesity" when study is proteomics, not obesity)
- LLM misses multi-disease aspect: "breast cancer AND normal controls" → GT=['breast cancer', 'normal'], LLM returns only 'breast cancer'

**4. Root Cause: C + G (mixed)**
- CATEGORY C: LLM hallucinated wrong disease (obesity when study is proteomics)
- CATEGORY G: Single value extracted, but GT requires per-sample disease status

### ROOT CAUSE VERDICT

**Problem**: Two failure modes:
1. **Hallucination**: LLM invents disease context not supported by text
2. **Incomplete extraction**: Multi-disease studies (tumor + normal) reduce to single value

**Fix Location**:
- **extractor.py → prompt**: "What disease(s) are studied? List all including 'normal' if control samples are present."
- **Validation**: Constrain to disease names, reject organism names ("Homo sapiens") as disease
- **Include control status**: If study title says "cancer vs normal", require both "cancer" and "normal" in output
- **template_loader.py**: Accept that disease is sample-level; require per-file assignments for multi-disease studies

---

## COLUMN: Characteristics[CleavageAgent]

### Failing Instances (10+ instances)
- **PXD001558**: Pipeline='Lys-C', GT='Trypsin', sim=0.333
- **PXD003531**: Pipeline='Trypsin', GT='Lys-C', sim=0.333
- **PXD003977**: Pipeline='Trypsin', GT=['leukocyte elastase', 'Trypsin'], PARTIAL
- **PXD004143**: Pipeline='LysC', GT='Trypsin', sim=0.364
- **PXD005463**: Pipeline='trypsin/P', GT='Trypsin', sim=0.750
- **PXD005539**: Pipeline='liposomes', GT='Trypsin', sim=0.125

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- YES usually: "Trypsin", "Lys-C", "leukocyte elastase" found in methods section
- Curator kept exact or standardized name

**2. Transformation:**
- Source: "Lys-C (Wako)" → GT: "Lys-C" (curator removed vendor)
- Source: "trypsin/P" → GT: "Trypsin" (curator dropped proteolytic specificity marker "/P")

**3. Pipeline vs. Source:**
- LLM correctly identifies cleavage agent when explicitly named
- BUT: When MULTIPLE agents used (Lys-C for 3h, then Trypsin overnight), LLM picks one
- Pipeline returns SINGLE agent; GT sometimes lists multiple

**4. Root Cause: A + G**
- CATEGORY A: LLM extracted correct agent but WRONG FORM (trypsin/P vs Trypsin, LysC vs Lys-C)
- CATEGORY G: Single agent extracted, but GT lists multiple (sequential digestion)

### ROOT CAUSE VERDICT

**Problem**: Two issues:
1. **Text form normalization**: "trypsin/P" → "Trypsin", "LysC" → "Lys-C" (SDRF standard)
2. **Multi-agent studies**: "Lys-C then Trypsin" — LLM extracts one, GT lists both

**Fix Location**:
- **normalizer.py → normalize_cleavage_agent()**:
  - Standardize: "trypsin/P" → "Trypsin", "lys-c" → "Lys-C", "lysc" → "Lys-C"
  - Remove vendor info: "Trypsin (Sigma)" → "Trypsin"
  - Support multiple: "Lys-C + Trypsin" → ['Lys-C', 'Trypsin']
- **extractor.py → prompt**: "List ALL cleavage agents used, in order. Example: Lys-C, then Trypsin"
- **template_loader.py**: Store up to 2 cleavage agents (Characteristics[CleavageAgent], [.1])
- **Validation**: If result is "liposomes" or clearly not an enzyme, reject and leave blank

---

## COLUMN: Characteristics[Label]

### Failing Instances (10+ instances)
- **PXD001281**: Pipeline='dimethyl', GT='Label free', sim=0.222
- **PXD001558**: Pipeline='SILAC', GT=['SILAC heavy', 'SILAC medium', 'SILAC light'], PARTIAL
- **PXD002266**: Pipeline='TMT6plex', GT=['TMT126','TMT127','TMT128','TMT129','TMT130','TMT131'], sim=0.571
- **PXD004683**: Pipeline='label free sample', GT=['TMT126','TMT127',...], sim=0.000
- **PXD005207**: Pipeline='metabolic label', GT=['ITRAQ114','ITRAQ115',...], sim=0.000
- **PXD005463**: Pipeline='label free sample', GT=['SILAC heavy R:13C(6)15N(4)', ...], sim=0.093

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- YES: "TMT6plex", "SILAC", "label-free" appear in methods
- Curator sometimes expands: "TMT6plex" → ['TMT126', 'TMT127', 'TMT128', ...] (individual TMT tags)

**2. Transformation:**
- Source: "TMT 6-plex labeling" → GT: "TMT6plex" (curator normalized to SDRF form)
- Source: "6-plex TMT" → GT: ['TMT126','TMT127','TMT128','TMT129','TMT130','TMT131'] (curator enumerated per-channel tags)
- Per-sample assignment: each sample has a SPECIFIC channel tag, not the kit name

**3. Pipeline vs. Source:**
- LLM correctly identifies labeling method (SILAC, TMT, label-free)
- BUT: Confuses label TYPE with label SPECIFICATION
  - LLM returns: "TMT6plex" (label kit)
  - GT expects: ['TMT126', 'TMT127', ...] (individual isotopic labels, one per sample/row)
- When label not found, LLM hallucinates "metabolic label" or "label free sample"

**4. Root Cause: A + D**
- CATEGORY A: LLM extracted correct concept (TMT labeling) but wrong TEXT FORM (TMT6plex vs individual tag IDs)
- CATEGORY D: LLM extracted right value but in wrong form (should enumerate tags, not kit name)

### ROOT CAUSE VERDICT

**Problem**: SDRF Label field expects SPECIFIC label IDs per sample, not general label type. "TMT6plex" is not SDRF-compliant; each row must have "TMT126", "TMT127", etc.

**Why**:
1. Normalizer has LABEL_ACCESSIONS mapping but extracts generic names
2. When LLM says "SILAC", GT lists 'SILAC light', 'SILAC medium', 'SILAC heavy' (isotopic variants per sample)
3. Template_loader.py doesn't expand label type to specific label IDs

**Fix Location**:
- **normalizer.py → normalize_label()**:
  - If label is "TMT6plex" or "TMT6": expand to ['TMT126','TMT127','TMT128','TMT129','TMT130','TMT131']
  - If label is "SILAC": expand to ['SILAC light', 'SILAC medium', 'SILAC heavy']
  - Use LABEL_ACCESSIONS config to auto-expand known label kits
- **extractor.py → prompt**: "What is the isotopic label or tag? List all variants if SILAC (light/medium/heavy) or TMT (126, 127, ...) was used."
- **template_loader.py**: Support multiple label slots; assign per-sample label based on file_assignments
- **Per-sample assignment**: For TMT, each sample file maps to a specific channel; need file-to-channel mapping from study design

---

## COLUMN: Characteristics[CellType]

### Failing Instances (10+ instances)
- **PXD001061**: Pipeline='epithelial cell', GT='epithelial', sim=0.800 (boundary case)
- **PXD001281**: Pipeline='epithelial', GT='epithelial cell', sim=0.800 (boundary case)
- **PXD001558**: Pipeline='epithelial cells', GT=['epithelial', 'endothelial'], sim=0.769
- **PXD002395**: Pipeline='epithelial', GT=['epithelial', 'Not Applicable', ...], PARTIAL
- **PXD003209**: Pipeline='cells', GT='epithelial', sim=0.400
- **PXD003531**: Pipeline='Epithelial', GT='epithelial cells', sim=0.692
- **PXD005445**: Pipeline='neuron', GT=['not applicable', 'Not Applicable'], sim=0.200

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- PARTIAL: Source says "epithelial cells", GT says "epithelial" (curator abstracted)
- Source says "epithelial", GT says "epithelial cell" (curator added singular form)
- Inconsistent transformation — no consistent rule

**2. Transformation:**
- Source: "epithelial cells" → GT: "epithelial" (curator removed plural/cell designation)
- Source: "epithelial cell line" → GT: "epithelial cell" (curator kept both)

**3. Pipeline vs. Source:**
- LLM correctly identifies cell types when explicitly named
- Variation: "epithelial cells" → LLM may return any of "epithelial", "epithelial cell", "epithelial cells"
- Multi-cell-type (epithelial + endothelial): LLM picks one
- Boundary case: "epithelial cell" vs "epithelial" → sim=0.800

**4. Root Cause: A + G**
- CATEGORY A: Correct concept but wrong text form (epithelial vs epithelial cell)
- CATEGORY G: Single value when multiple cell types present

### ROOT CAUSE VERDICT

**Problem**: Inconsistent SDRF standard for CellType. "epithelial" vs "epithelial cell" — sim=0.800 boundary case causes failure.

**Fix Location**:
- **normalizer.py → normalize_cell_type()**:
  - Decide on canonical form: with or without "cell" suffix
  - Standardize: "epithelial cells" → "epithelial" (drop plural "cells")
  - OR: "epithelial" → "epithelial cell" (add "cell" where missing)
  - Lookup against known cell type ontologies (Cell Ontology CL: terms)
- **Multi-value**: If text says "epithelial and endothelial cells", return ['epithelial', 'endothelial']

---

## COLUMN: Characteristics[DevelopmentalStage]

### Failing Instances
- **PXD001468**: Pipeline='Fetus', GT='embryo stage', sim=0.235
- **PXD002395**: Pipeline='adult', GT=['Not Applicable', 'Fetus'], sim=0.211
- **PXD002870**: Pipeline='adult', GT='9W-12W', sim=0.000
- **PXD003028**: Pipeline='adult', GT='Adult', sim=0.800 (capitalization boundary)

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- SOMETIMES: "fetal", "adult", "9 weeks" appear in text
- MOSTLY NOT: Curator inferred developmental stage from context (age, gestation weeks)

**2. Transformation:**
- Source: "fetal tissue" → GT: "Fetus" (curator standardized)
- Source: age "9-12 weeks" → GT: "9W-12W" (curator parsed age range)
- "adult" → "Adult" (capitalization)

**3. Root Cause: C (dominant) + B + A**
- CATEGORY C: LLM hallucinated "adult" when methods describe fetal/embryonic tissue
- CATEGORY B: Curator normalized "fetus" to standard SDRF term not in source
- CATEGORY A: "adult" vs "Adult" — capitalization boundary case

### ROOT CAUSE VERDICT

**Problem**: DevelopmentalStage is mostly NOT in publication text; curator inferred from context.

**Fix Location**:
- **Capitalization**: Title Case for all values to avoid sim=0.800 boundary failures
- **Recommendation**: EXCLUDE from automated extraction. This field requires explicit sample age/developmental stage in metadata.

---

## COLUMN: Characteristics[Age]

### Failing Instances
- **PXD002395**: Pipeline='31Y', GT=['58Y', 'Not Applicable', '48Y', '30Y6M', '15Y', '14Y'], sim=0.667
- **PXD003531**: Pipeline='50Y', GT=['Not Applicable', '60Y'], sim=0.667
- **PXD005539**: Pipeline='unknown', GT=['54Y', '53Y', '51Y'], sim=0.000

### ROOT CAUSE VERDICT

Similar to DevelopmentalStage — GT rarely found in publication text, mostly curator-provided from per-sample metadata.

**Fix Location**: EXCLUDE from automated extraction. Per-sample age requires sample-level metadata, not study-level text analysis.

---

## COLUMN: Usage

### Failing Instances
- **PXD001281**: Pipeline='Public', GT=['Public', 'Private'], PARTIAL
- **PXD002266**: Pipeline='Private', GT=['Public', 'Private'], PARTIAL
- **PXD004683**: Pipeline='Private', GT=['Public', 'Private'], PARTIAL
- **PXD005463**: Pipeline='Private', GT=['Public', 'Private'], PARTIAL

### ROOT CAUSE VERDICT

**Problem**: Usage is a SDRF administrative field (public/private data release status), NOT described in publications.

**Fix Location**: Remove Usage from automated extraction. It must be sourced from PX project metadata (is data public? are some samples embargoed?). Some PXDs have mixed Public/Private samples; this information is only available from PX submission metadata.

---

## COLUMN: Characteristics[CellLine]

### Failing Instances
- **PXD001281**: Pipeline='Q Exactive' (WRONG!), GT='epithelial cell', sim=0.800
- **PXD001468**: Pipeline='HEK293', GT='HEK-293 cell', sim=0.667
- **PXD001558**: Pipeline='not applicable', GT=['MDAMB231 subpopulation LM2-4175', 'HUVEC', ...], sim=0.089

### Analysis

**1. Is GT VERBATIM in GT_SRC?**
- YES: "HEK293", "HUVEC", "MDAMB231" found in methods
- Curator standardized (HEK-293 cell, MDAMB231 subpopulation ...)

**2. Transformation:**
- Source: "HEK293 cells" → GT: "HEK-293 cell" (curator added hyphen, singular)
- Source: "MDAMB231 breast cancer cells" → GT: "MDAMB231 subpopulation LM2-4175" (curator added specificity)

**3. Root Cause: A + C**
- CATEGORY A: Correct concept but wrong text form (HEK293 vs HEK-293 cell)
- CATEGORY C: Hallucination (instrument name "Q Exactive" confused as cell line)

### ROOT CAUSE VERDICT

**Problem**: Cell line standardization needed; LLM sometimes confuses cell line with other fields (PXD001281: instrument name confused as cell line).

**Fix Location**:
- **normalizer.py → normalize_cell_line()**: Standardize format (HEK293 → HEK-293, add "cell" suffix)
- **Validation**: Reject values that match instrument names, organization names, or other field values
- **extractor.py → constraint**: Query cell line separately; cell line is specific cell culture names only (not generic descriptions)

---

## GLOBAL PATTERNS & CROSS-COLUMN VERDICTS

### Pattern 1: Per-Sample vs. Study-Level Fields

Many failures stem from extracting STUDY-LEVEL summary and filling ALL ROWS with the same value, when SDRF requires PER-SAMPLE variety.

**Affected Columns**:
- Characteristics[Sex] (some samples male, some female)
- Characteristics[Disease] (some normal, some diseased)
- Characteristics[OrganismPart] (colorectal study: colon AND rectal tissue)
- Characteristics[Age] (samples from different ages)
- Characteristics[BiologicalReplicate] (replicates 1, 2, 3, ... but LLM returns 1)

**Solution**: These fields CANNOT be filled by study-level LLM extraction. Require either:
1. Per-file/per-sample metadata assignments in file_assignments dict
2. Filename inference patterns (e.g., "M_" = male, "F_" = female in filename)
3. Manual curation

### Pattern 2: Filename Inference Over-Extraction

Patterns matching digits in filenames extract WRONG sets:
- Date components (YYYYMMDD) mistaken for replicate/fraction IDs
- Multiple numeric components extracted separately (date + sample + tech ID all extracted)
- No filtering for reasonable values

**Affected Columns**:
- Characteristics[BiologicalReplicate] (extracts '26', '526' from date 20130526)
- Comment[FractionIdentifier] (extracts random digits)

**Solution**: Tighten filename patterns:
- Skip first 8 digits (YYYYMMDD date pattern)
- Only match EXPLICIT labels (rep, r, F, f + digit)
- Validate extracted set is contiguous/reasonable

### Pattern 3: LLM Extraction Gaps + Default Hardcoding

When LLM extraction fails or filename inference doesn't match, template_loader.py falls back to hardcoded defaults (usually '1' or 'Not Applicable'). But GT often requires multiple values.

**Affected Columns**:
- Characteristics[BiologicalReplicate] (defaults to '1', but GT=['1','2','3','4','5','6'])
- Comment[FractionIdentifier] (defaults to '1', but GT=['1',...,'15'])

**Solution**: Remove hardcoded defaults. If extraction fails, leave field BLANK. Do NOT fill with false values.

### Pattern 4: Text Form Normalization (SDRF Controlled Vocabulary)

LLM extracts correct CONCEPT but in wrong TEXT FORM:
- "ion trap" vs "IonTrap" (MS2MassAnalyzer)
- "collision-induced dissociation" vs "CID" (FragmentationMethod)
- "trypsin/P" vs "Trypsin" (CleavageAgent)
- lowercase "leaf" vs "Leaf" (OrganismPart) — causes sim=0.750 boundary failure
- "TMT6plex" vs individual channel tags "TMT126", "TMT127", ... (Label)

**Solution**: Add normalization layers in normalizer.py for each field mapping free text → SDRF controlled vocabulary.

### Pattern 5: Curator Transformations Not in Source

Many GT values DO NOT APPEAR in publication text. Curator applied:
- Abbreviations (collision-induced dissociation → CID)
- Expansions (colorectal → colon and rectal tumors)
- Ontology terms (SDRF vocabulary: organism part, synthetic, IonTrap)
- Per-sample inferences from metadata not in publication

**Affected Columns**: Most failing columns show GT_SRC=[—]

**Solution**: For fields where source text is unavailable, either:
1. Use external metadata (file assignments, PX metadata)
2. Mark for manual curation
3. Accept that 100% automation is impossible for those fields

### Pattern 6: Multi-Value Fields Extracted as Singles

Many studies have multiple values per column, but LLM returns single value:
- Fragmentation method: "CID or ETD" → extracted as 'ETD' only
- Cleavage agents: "Lys-C then Trypsin" → extracted as 'Lys-C' only
- Labels: "SILAC light/medium/heavy" → extracted as 'SILAC' only
- Disease: "cancer and normal" → extracted as 'cancer' only

**Solution**: Update prompts to explicitly request multi-value lists.

### Pattern 7: AgglomerativeClustering Boundary Cases

Several fields fail at EXACTLY sim=0.800 due to AgglomerativeClustering threshold (distance=0.200 > threshold=0.19999...).

**Examples**:
- "Q Exactive Plus" vs "Q Exactive" → sim=0.800 → FAILS
- "colon mucosa" vs "Human colon mucosa" → sim=0.800 → FAILS
- "epithelial cell" vs "epithelial" → sim=0.800 → FAILS
- "heart" vs "Heart" → sim=0.800 → FAILS
- "adult" vs "Adult" → sim=0.800 → FAILS

**Solution**: Normalization to exact SDRF controlled vocabulary terms would eliminate these boundary cases. Do not add "human" prefix, "Plus" suffix, or vary case from the GT expected term.

---

## SUMMARY TABLE: ROOT CAUSE VERDICTS BY COLUMN

| Column | Primary Root Cause | Secondary | Fix Strategy | Priority |
|--------|-------------------|-----------|-----------|----------|
| Comment[FragmentMassTolerance] | C + B (LLM halluc + curator normalization) | Unit confusion | Instrument context + validation | HIGH |
| Comment[FragmentationMethod] | A + G (missing multi-value) | Prompt enhancement | Split "or" methods | HIGH |
| Characteristics[BiologicalReplicate] | E + F (filename over-infer + default) | Validation | Tighten patterns, remove defaults | CRITICAL |
| Characteristics[Modification] | A + D (wrong slot order) | Prompt split | Separate fixed/variable, reorder | HIGH |
| Comment[Instrument] | A + C (wrong form + halluc) | Extraction quality | Better prompts + validation | HIGH |
| Comment[MS2MassAnalyzer] | A (depends on Instrument) | Cascading failure | Fix Instrument first | MEDIUM |
| Characteristics[OrganismPart] | B + G (per-sample + curator transform) | Source varies | Use file-level metadata or exclude | MEDIUM |
| Characteristics[MaterialType] | A + B + C (ambiguous field) | SDRF spec unclear | Normalize to controlled vocabulary | MEDIUM |
| Characteristics[Sex] | G (per-sample, not study-level) | Data scarcity | Exclude or file-level metadata | MEDIUM |
| Comment[FractionIdentifier] | E + F (filename mismatch + default) | Validation | Better patterns, remove defaults | CRITICAL |
| Characteristics[Disease] | C + G (halluc + multi-value) | Source scarcity | Exclude or enhance prompts | MEDIUM |
| Characteristics[CleavageAgent] | A + G (form + multi-agent) | Normalization | Standardize + support multiple | HIGH |
| Characteristics[Label] | A + D (kit name vs label IDs) | Expansion needed | Expand TMT/SILAC to specific tags | HIGH |
| Characteristics[CellType] | A + G (form + multi-value) | Normalization | Standardize format + vocab | MEDIUM |
| Characteristics[DevelopmentalStage] | C + B (halluc + curator inference) | Source scarcity | Exclude (metadata field) | MEDIUM |
| Characteristics[Age] | F (curator-provided) | Per-sample | Exclude (metadata field) | LOW |
| Usage | F (hardcoded) | Metadata | Remove from extraction | LOW |
| Characteristics[CellLine] | A + C (form + halluc) | Normalization | Normalize + validate against DB | MEDIUM |

**Root Cause Category Reference:**
- **A**: Correct concept, wrong text form (form/normalization issue)
- **B**: Curator transformation not in source text (post-processing or ontology mapping needed)
- **C**: Wrong concept — LLM hallucination
- **D**: Right value, wrong slot or wrong level of specificity
- **E**: Filename inference pattern fires on wrong component
- **F**: Hardcoded default used when extraction fails
- **G**: Single value extracted but GT requires per-sample multi-value
- **H**: Slot ordering issue (e.g., fixed vs variable modifications)

---

## IMPLEMENTATION ROADMAP

### Phase 1: CRITICAL (Fix fundamental extraction issues)
1. **BiologicalReplicate**: Tighten filename patterns, remove hardcoded '1'
2. **FractionIdentifier**: Same — remove false positives from filenames, remove hardcoded '1'
3. **Modifications**: Split LLM query into fixed/variable; reorder slots (fixed first)
4. **FragmentationMethod**: Enhance prompt to handle "X or Y" → ['X', 'Y']

### Phase 2: HIGH (Improve quality of working extractions)
1. **Instrument**: Better LLM prompts (require exact model name) + validation against INSTRUMENT_ACCESSIONS
2. **CleavageAgent**: Normalize forms + support multiple agents in sequence
3. **Label**: Expand label types to specific label IDs (TMT6plex → TMT126..TMT131)
4. **FragmentMassTolerance**: Add unit validation + instrument-context injection

### Phase 3: MEDIUM (Address per-sample vs. study-level mismatch)
1. **Sex**, **Disease**, **OrganismPart**, **Age**: Decide on approach (file-level metadata vs. exclude)
2. Enhance file_assignments dict to support these fields per-file
3. Update template_loader.py to check file-level before study-level
4. **Capitalization boundary fixes**: Title Case normalization for all free-text fields

### Phase 4: STRUCTURAL
1. Clarify SDRF spec for ambiguous fields (MaterialType, CellType, DevelopmentalStage)
2. Document expected value formats (SDRF controlled vocabulary per field)
3. Create validation schema for post-extraction quality checks
4. Add per-field unit tests using diagnostic GT data

---

*Analysis based on 46 diagnostic files from data/diagnostics/, covering 300+ failing column instances across all training PXDs.*
