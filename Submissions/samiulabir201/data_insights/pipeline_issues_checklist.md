# Pipeline Issues Checklist
> Generated from 42 training PXD diagnostic files (2026-03-28)
> Each item = one fixable rule. Check off when addressed in code.

---

## CATEGORY A — Filename Inference Fires on Wrong Numbers

### A1 — Terminal numeric suffix mistaken for fraction/replicate
- [ ] **Pattern:** `[\._\-](\d{1,3})\.raw$` in `FRACTION_PATTERNS` / `[_\-.](\\d+)[_\-.]?(?:rep|r)` in `REPLICATE_PATTERNS` fires on filenames where the trailing number is a file index, not a biological unit
- **Affected:** PXD004682, PXD004683, PXD004684, PXD004732, PXD005207, PXD005354 — GT is `['1']` but pipeline infers `['1','2','3','4','5']`
- **Evidence:** Files like `LC-MS-1.raw`, `LC-MS-2.raw` → both patterns trigger; GT = single biorep='1'
- **Fix:** `normalizer.py` — add guard: if ALL files in the set match and the GT context implies no fractionation, don't fire. OR: only fire when >1 unique inferred value AND value is consistent with the study type
- **Priority:** HIGH — causes false multi-replicate/fraction in ≥10 PXDs

### A2 — `Fr{N}` fraction pattern not recognized
- [ ] **Pattern:** Filenames encode fraction as `Fr8`, `Fr22`, `Fr33` (e.g. `ScltlMsclSet6BRPhsFr8.raw`) — none of the `FRACTION_PATTERNS` match this
- **Affected:** PXD011967 (33 fractions), any study with `Fr{N}` suffix
- **Fix:** `normalizer.py` — add `re.compile(r'[Ff]r(\d+)\.(?:raw|mzml)$')` to `FRACTION_PATTERNS`
- **Priority:** HIGH

### A3 — Date timestamp extracted as replicate
- [ ] **Pattern:** Filenames containing dates like `2010Mar9-01`, `2010Mar11-02` → `infer_replicate_from_filename` reads `-01`/`-02` and returns 1, 2 — but the actual replicate group is encoded in the date portion (`Mar9`, `Mar10`, `Mar11` = reps 1,2,3)
- **Affected:** PXD000070 — GT has reps {1,2,3} but pipeline returns {1,2}
- **Fix:** `normalizer.py` — add pattern for date-run format or add a length/context check. Dates `\d{4}[A-Za-z]{3}\d+` should not trigger replicate extraction

---

## CATEGORY B — Modification Slot Issues

### B1 — Modification slots reversed (Oxidation slot 0, Carbamidomethyl slot 1)
- [ ] **Pattern:** Some GT files use reversed slot order: Oxidation in slot 0, Carbamidomethyl in slot 1. Pipeline always puts Carbamidomethyl first (slot 0).
- **Affected:** PXD004682, PXD004683, PXD004684 — GT slot 0 = `Oxidation`, slot 1 = `Carbamidomethyl`; pipeline outputs reversed
- **Evidence:** `sim('Carbamidomethyl','Oxidation')=0.250` → F1=0 on both slots
- **Fix:** `extractor.py` — LLM prompt should match the ordering used in the paper's methods description, not assume Carbamidomethyl-first

### B2 — NT= suffix contamination in modification values
- [ ] **Pattern:** Pipeline outputs `Carbamidomethyl (C) fixed`, `Oxidation (M) variable`, `Phospho (S,T,Y) variable` — the `(residue) type` qualifiers are appended to the NT= value
- **Affected:** PXD001819 (passes after normalizer strips them), PXD004732 — GT has bare `Carbamidomethyl`, `Oxidation`
- **Evidence:** `sim('Carbamidomethyl (C) fixed','Carbamidomethyl')=0.750` → F1=0
- **Fix:** `normalizer.py` — strip ` (X)` parenthetical and trailing `fixed`/`variable` from modification NT values in `normalize_study_metadata()`

### B3 — Modification slot cascade (missing N-term Acetyl shifts slots 2-4)
- [ ] **Pattern:** LLM misses `Acetyl (Protein N-term)` and puts something else in slot 2, cascading Deamidated→slot3, Phospho→slot4 (should be slots 3,4 correct but now slot 2 wrong)
- **Affected:** PXD009157 — GT: [Carbamidomethyl, Oxidation, Acetyl, Deamidated, Phospho]; Pipeline: [Carbamidomethyl, Oxidation, Deamidated, Phospho, Glu->pyro-Glu]
- **Fix:** `extractor.py` — add N-terminal Acetylation to the LLM prompt as a commonly missed modification; also add rule: if study has phospho enrichment, expect [Carbamidomethyl, Oxidation, Acetyl(N-term), Phospho] as the base set

### B4 — Wrong modification hallucinated (LLM defaults to Oxidation when GT has Deamidated)
- [ ] **Pattern:** LLM reliably extracts `Oxidation` as a variable mod even when the GT specifies `deamidated` as the only variable mod
- **Affected:** PXD011967 — GT slot 1 = `deamidated`; pipeline outputs `Oxidation`
- **Fix:** `extractor.py` — LLM must read the actual search parameters from methods section, not assume Oxidation(M) is always a variable mod

---

## CATEGORY C — Label Extraction

### C1 — TMT channel labels: "TMT6plex" instead of per-channel IDs
- [ ] **Pattern:** LLM outputs `TMT6plex` (reagent name) instead of `['TMT126','TMT127','TMT128','TMT129','TMT130','TMT131']` (per-channel IDs)
- **Affected:** PXD009157, PXD011967 — all TMT studies with per-channel GT
- **Evidence:** `sim('TMT6plex','TMT126')=0.571` → F1=0
- **Fix:** `extractor.py` — when label=TMT6plex detected, the sample_groups must assign individual TMT channels (TMT126-TMT131) to the 6 samples. Add logic: if label_type=TMT6, enumerate TMT126/127/128/129/130/131 across the 6 channels

### C2 — iTRAQ channel labels: "metabolic label" instead of channel IDs
- [ ] **Pattern:** LLM outputs `metabolic label` for an iTRAQ study; GT expects `['ITRAQ114','ITRAQ115','ITRAQ116','ITRAQ117']`
- **Affected:** PXD005207
- **Evidence:** `sim('metabolic label','ITRAQ114')=0.000` → F1=0
- **Fix:** `extractor.py` — same as C1: when iTRAQ4 detected, enumerate ITRAQ114/115/116/117; when iTRAQ8, enumerate ITRAQ113-121

### C3 — "label free sample" instead of "label free"
- [ ] **Pattern:** Pipeline outputs `label free sample` (from `NT=label free sample;AC=MS:1002038`) but some GT files use bare `label free`
- **Affected:** PXD004683 — GT is TMT (so label type is entirely wrong), but also seen in label-free PXDs where sim=0.741
- **Fix:** `normalizer.py` — normalize `label free sample` → `label free` in `normalize_study_metadata()`. Also fix the root cause: PXD004683's LLM extracted wrong label type entirely (label free instead of TMT)

---

## CATEGORY D — Instrument Name Issues

### D1 — "Q Exactive Plus" vs "Q Exactive" boundary case (sim=0.800)
- [ ] **Pattern:** LLM adds "Plus" qualifier; GT has bare "Q Exactive". Similarity=0.800 EXACTLY, but sklearn's AgglomerativeClustering assigns DIFFERENT cluster IDs at this threshold due to float precision (0.200 > 0.19999…)
- **Affected:** PXD002222, PXD004705, PXD004939 — F1=0 despite being the right instrument family
- **Evidence:** `sim('Q Exactive Plus','Q Exactive')=0.800` → PARTIAL mode → F1=0
- **Fix (option 1):** `extractor.py` — add post-processing: if instrument contains "Q Exactive" but pub text only says "Q Exactive" (without Plus/HF/HF-X), strip the qualifier
- **Fix (option 2):** `normalizer.py` — add instrument synonym normalization: map `Q Exactive Plus` → `Q Exactive` when pub text doesn't explicitly say "Plus"

### D2 — Compound instrument name extracted (LC system + MS combined)
- [ ] **Pattern:** LLM extracts the full LC-MS system name including the LC component, e.g. `Rslc-Qexactive Plus`
- **Affected:** PXD004684 — `sim('Rslc-Qexactive Plus','Q Exactive Plus')=0.765`
- **Fix:** `normalizer.py` — strip common LC prefixes from instrument names: `RSLC-`, `nanoLC-`, `UltiMate`, `Easy-nLC`

### D3 — Completely wrong instrument (LLM hallucination)
- [ ] **Pattern:** LLM extracts an instrument not mentioned in the pub (e.g. `Q Exactive HF` for a study that used `LTQ Orbitrap Elite`; `blood plasma` for OrganismPart of a brain study)
- **Affected:** PXD001558 (wrong instrument), PXD004987 (`Q Exactive HF` vs `LTQ Orbitrap Elite`)
- **Fix:** `extractor.py` — instrument must be directly quoted from the methods section, not inferred from lab context

---

## CATEGORY E — OrganismPart / MaterialType

### E1 — Over-specified OrganismPart (too detailed vs GT)
- [ ] **Pattern:** Pipeline outputs specific pathology term instead of anatomical location
- **Affected:** PXD004683 `lung squamous cell` vs GT `lung`; PXD004684 `Lung squamous cell` vs GT `['lung tumor-adjacent tissues','lung squamous cell carcinoma tissue']`
- **Fix:** `extractor.py` — separate Disease from OrganismPart. Disease field should carry the pathology; OrganismPart should carry the anatomy only

### E2 — Wrong OrganismPart entirely (LLM hallucination)
- [ ] **Pattern:** LLM picks an organ mentioned in background/related-work text instead of the actual sample
- **Affected:** PXD004987 `blood plasma` vs GT `Brain` (neuromelanin granules from brain); PXD004939 `Seedling` vs GT `Leaf`
- **Fix:** `extractor.py` — OrganismPart should be extracted from the sample preparation section, not disease background

### E3 — MaterialType default "cell" instead of "lysate" / "synthetic" / "tissue"
- [ ] **Pattern:** LLM defaults to `cell` as material type
- **Affected:** PXD001819 `cell` vs GT `lysate`; PXD004732 `cell` vs GT `synthetic`
- **Fix:** `extractor.py` — add explicit extraction for material type: lysate (cell lysate proteomics), synthetic (synthetic peptide library), tissue (biopsy/organ), cell (cultured cells intact)

---

## CATEGORY F — Case Sensitivity

### F1 — Lowercase organism part vs title-case GT
- [ ] **Pattern:** LLM outputs lowercase (`leaf`, `heart`, `muscle`) but GT uses Title Case (`Leaf`, `Heart`, `Muscle`)
- **Affected:** PXD002222 `leaf` vs `Leaf` (`sim=0.750` → F1=0); PXD004939 `Seedling` vs `Leaf`
- **Fix:** `normalizer.py` — title-case all single-word organism part values in `normalize_study_metadata()`

### F2 — MS2MassAnalyzer case: "orbitrap" vs "Orbitrap"
- [ ] **Pattern:** `infer_ms2_from_instrument()` returns lowercase `orbitrap` but GT uses `Orbitrap` (capital O)
- **Affected:** PXD004732 — `sim('orbitrap','Orbitrap')=0.875` → PARTIAL mode
- **Fix:** `normalizer.py:infer_ms2_from_instrument()` — capitalize return values: `"Orbitrap"`, `"IonTrap"`, not `"orbitrap"`, `"ion trap"`

### F3 — Sex field case mismatch
- [ ] **Pattern:** Pipeline outputs `Female` (capital F) but GT is `male` (lowercase); or vice versa
- **Affected:** PXD002086, PXD002087 `Female` vs GT `male`
- **Fix:** `normalizer.py` — lowercase all sex values; GT and sub both lowercased before comparison. Or ensure consistent casing in extraction

---

## CATEGORY G — Disease Field Errors

### G1 — Disease name instead of pathogen name
- [ ] **Pattern:** LLM outputs common disease name (`Bacterial blight`) but GT uses the pathogen's Latin name (`Xanthomonas oryzae pv. oryzae`)
- **Affected:** PXD002222
- **Fix:** `extractor.py` — for plant infection studies, extract the pathogen organism name for Disease field, not the disease symptom name

### G2 — LLM hallucinates disease unrelated to study
- [ ] **Pattern:** LLM extracts a disease term from background literature rather than the actual experimental condition
- **Affected:** PXD004987 `obesity` for a brain/neuromelanin study (GT: `normal`); PXD004682/4683 `Colon adenocarcinoma` for a lung study (GT: `control`, `squamous cell carcinoma`)
- **Fix:** `extractor.py` — disease must match the experimental samples described in the methods, not conditions mentioned in the introduction

### G3 — Generic disease instead of specific subtypes
- [ ] **Pattern:** LLM extracts a broad disease term, GT has multiple specific subtypes
- **Affected:** PXD003531 `ovarian cancer` vs GT `{'high grade serous ovarian cancer','normal','epithelial ovarian cancer'}`
- **Fix:** `extractor.py` — when GT has per-sample disease labels, the sample_groups must encode each label. Prompt should require per-sample disease assignment

---

## CATEGORY H — Mass Tolerance Values

### H1 — Fragment mass tolerance: wrong value or wrong unit
- [ ] **Pattern:** LLM writes a precursor-appropriate value (e.g., `20 ppm`, `0.02 Da`) into the fragment tolerance field
- **Affected:** PXD002222 `20 ppm` vs `50 mmu`; PXD000070 `0.02 Da` vs `1.0005 Da`; PXD004987 `20 ppm` vs `0.4 Da`; PXD005207 `0.1 Da` vs `0.02 Da`; PXD004732 `0.01 Da` vs `20 ppm`
- **Pattern:** Ion trap instruments should have ~1 Da fragment tolerance; Orbitrap ~0.02 Da; Q Exactive HCD ~0.02 Da or 20 ppm
- **Fix:** `extractor.py` — add instrument-aware fragment tolerance rules:
  - `LTQ` / ion trap: ~`1.0 Da` or `0.6 Da`
  - `Q Exactive` / HCD: `0.02 Da` or `20 ppm`
  - `Orbitrap Fusion` HCD: `0.02 Da`
  - Also: do not confuse ppm (precursor) with Da/mmu (fragment) units

### H2 — Precursor mass tolerance wrong value
- [ ] **Pattern:** LLM picks a plausible but wrong ppm value
- **Affected:** PXD001819 `20 ppm` vs `5 ppm`
- **Fix:** `extractor.py` — require exact extraction from methods text, not default values

---

## CATEGORY I — CleavageAgent

### I1 — Always takes cleavage_agents[0], misses primary enzyme
- [ ] **Pattern:** LLM returns `[Trypsin, Lys-C]` ordered by appearance in text; template takes index 0 (Trypsin) but GT expects Lys-C
- **Affected:** PXD011967 — `sim('Trypsin','Lys-C')=0.333` → F1=0
- **Fix:** `template_loader.py:140` — change `cleavage_agents[0]` logic; or have LLM return only the primary enzyme used for complete digestion

---

## CATEGORY J — Biological Replicate

### J1 — LLM stores replicate COUNT as replicate ID
- [ ] **Pattern:** Publication says "3 biological replicates" → LLM stores `biological_replicate='3'` in study_meta → all rows get value '3' (overrides filename inference)
- **Affected:** PXD001819 — GT all rows = '1'; pipeline all rows = '3'
- **Fix:** `extractor.py` — distinguish "number of replicates" (count) from "replicate identifier" (per-sample ID). If value is a small integer and filenames don't support it as an ID, discard it

### J2 — Default '1' misses replicates 2 and 3
- [ ] **Pattern:** No LLM extraction, no filename match → hardcoded '1' for all rows. GT has {1,2,3}
- **Affected:** PXD002222, PXD002082 and others where filenames lack R1/R2/R3 markers
- **Fix:** `template_loader.py:105` — consider LLM-extracted sample_groups: if LLM returns 3 groups, assign replicate IDs 1/2/3 per group

---

## CATEGORY K — Fragmentation Method

### K1 — Only one method extracted when study used multiple
- [ ] **Pattern:** LLM extracts first-mentioned fragmentation method; GT has {ETD, CID} or {HCD, CID, ETD}
- **Affected:** PXD000070 `ETD` vs `{ETD,CID}`; PXD004732 `HCD` vs `{CID,HCD,ETD}`
- **Fix:** `extractor.py` — fragmentation_method should be a list; extract ALL methods mentioned in methods section

### K2 — Fragmentation method name: expanded form vs abbreviation
- [ ] **Pattern:** LLM outputs `collision-induced dissociation` but GT is `CID`; or vice versa
- **Affected:** PXD000651, PXD000652
- **Fix:** `normalizer.py` — add synonym normalization: map full names to abbreviations: `collision-induced dissociation`→`CID`, `higher-energy collisional dissociation`→`HCD`, `electron transfer dissociation`→`ETD`

---

## CATEGORY L — MS2MassAnalyzer

### L1 — Only one analyzer returned when study used both Orbitrap and IonTrap
- [ ] **Pattern:** `infer_ms2_from_instrument()` returns single value; GT has `['IonTrap','Orbitrap']` for hybrid instruments
- **Affected:** PXD004732 `orbitrap` vs `{IonTrap,Orbitrap}` (Orbitrap Fusion Lumos)
- **Fix:** `normalizer.py:infer_ms2_from_instrument()` — for hybrid instruments (LTQ Orbitrap, Orbitrap Fusion, Orbitrap Fusion Lumos), return both `['Orbitrap','IonTrap']`

---

## CATEGORY M — Usage Field

### M1 — Pub file list covers only Public or only Private rows
- [ ] **Pattern:** The pub JSON's `Raw Data Files` list is a subset of the GT file list, covering only files with one Usage value
- **Affected:** PXD011967 (all pub files = Private), PXD009157 (all pub files = Private), PXD004682/4683 (mix)
- **Fix:** The template building in `diagnose_pxd.py` / `run_train_eval.py` reads usage from GT when available. In the main pipeline (`run_pipeline.py`), Usage defaults to `Public` for all. The pipeline should be left as-is (no GT available at test time). This is an eval harness artifact, not a real pipeline bug for test submission.

---

## CATEGORY N — Fraction Identifier

### N1 — Non-fractionated study gets wrong fractions from filename numbers
- [ ] **Pattern:** Filename has `_R1`, `_R2`, `_R3` suffixes (technical replicate markers) which trigger `FRACTION_PATTERNS`; GT has fraction='1' for all
- **Affected:** PXD001819 — fractions {1,2,3} inferred; GT all fraction='1'
- **Fix:** `normalizer.py` — `infer_fraction_from_filename` pattern `[_\-][A-Za-z](\d{1,3}).raw$` should NOT fire on `_R1.raw` (R prefix = replicate, not fraction). Distinguish: `_F1.raw` → fraction, `_R1.raw` → replicate

### N2 — Fraction identifier extracted as both fraction AND replicate
- [ ] **Pattern:** Same pattern fires for both `infer_fraction_from_filename` and `infer_replicate_from_filename` on the same filename → both columns get the same spurious values
- **Affected:** PXD001819, PXD004732, PXD005207
- **Fix:** `normalizer.py` — mutually exclusive: if filename matches a replicate pattern, don't also infer fraction from it (and vice versa)

---

## CATEGORY O — OrganismPart Specificity (Multi-region studies)

### O1 — Single-value extraction when GT has per-sample organ labels
- [ ] **Pattern:** Multi-organ studies (TCGA colon subregions, developmental tissue panels) — pipeline picks one organ; GT has 5+ distinct values
- **Affected:** PXD002082 `Sigmoid Colon` vs `{Hepatic Flexure, Sigmoid Colon, Cecum, Transverse Colon, Ascending Colon}`
- **Fix:** `extractor.py` — for studies with multiple tissue sources, sample_groups must encode each tissue as a separate group with its own OrganismPart value

---

## SUMMARY TABLE

| Category | Issue | Affected PXDs | File to Fix |
|----------|-------|---------------|-------------|
| A1 | Terminal number fires fraction/replicate pattern | PXD004682-4684, PXD004732, PXD005207 | normalizer.py |
| A2 | `Fr{N}` pattern not recognized | PXD011967 | normalizer.py |
| A3 | Date-in-filename parsed as replicate | PXD000070 | normalizer.py |
| B1 | Modification slots reversed | PXD004682-4684 | extractor.py |
| B2 | NT= suffix on modification values | PXD011967, PXD004732 | normalizer.py |
| B3 | Missing Acetyl(N-term) cascades slots 2-4 | PXD009157 | extractor.py |
| B4 | Oxidation hallucinated instead of Deamidated | PXD011967 | extractor.py |
| C1 | TMT channel IDs vs reagent name | PXD009157, PXD011967 | extractor.py |
| C2 | iTRAQ channel IDs vs "metabolic label" | PXD005207 | extractor.py |
| C3 | "label free sample" vs "label free" | Multiple | normalizer.py |
| D1 | Q Exactive Plus vs Q Exactive (0.800 boundary) | PXD002222, PXD004705, PXD004939 | normalizer.py |
| D2 | LC+MS compound name extracted | PXD004684 | normalizer.py |
| D3 | Wrong instrument hallucinated | PXD004987, PXD001558 | extractor.py |
| E1 | OrganismPart over-specified with pathology | PXD004683, PXD004684 | extractor.py |
| E2 | Wrong OrganismPart entirely | PXD004987, PXD004939 | extractor.py |
| E3 | MaterialType defaults to "cell" | PXD001819, PXD004732 | extractor.py |
| F1 | Lowercase organism part vs Title Case GT | PXD002222 | normalizer.py |
| F2 | MS2MassAnalyzer lowercase vs capitalised | PXD004732 | normalizer.py |
| F3 | Sex field case mismatch | PXD002086, PXD002087 | normalizer.py |
| G1 | Disease name vs pathogen name | PXD002222 | extractor.py |
| G2 | Disease hallucinated from intro text | PXD004987, PXD004682-4683 | extractor.py |
| G3 | Generic disease vs specific subtypes | PXD003531 | extractor.py |
| H1 | Fragment tolerance wrong value/unit | PXD000070, PXD002222, PXD004987, PXD005207, PXD004732 | extractor.py |
| H2 | Precursor tolerance wrong value | PXD001819 | extractor.py |
| I1 | CleavageAgent always takes index 0 | PXD011967 | template_loader.py:140 |
| J1 | Replicate COUNT stored as replicate ID | PXD001819 | extractor.py |
| J2 | Default '1' misses replicates 2+ | PXD002222, PXD002082 | template_loader.py:105 |
| K1 | Only one fragmentation method extracted | PXD000070, PXD004732 | extractor.py |
| K2 | Full fragmentation name vs abbreviation | PXD000651, PXD000652 | normalizer.py |
| L1 | Single MS2 analyzer vs both (hybrid instrument) | PXD004732 | normalizer.py |
| M1 | Usage pub-file-list subset artifact | PXD011967, PXD009157 | eval harness only |
| N1 | _R1.raw triggers fraction inference | PXD001819 | normalizer.py |
| N2 | Same filename fires both fraction+replicate | PXD001819, PXD004732, PXD005207 | normalizer.py |
| O1 | Single organ extracted for multi-organ study | PXD002082 | extractor.py |

**Total distinct fixable issues: 35**
**Files to update: `normalizer.py` (15 fixes), `extractor.py` (16 fixes), `template_loader.py` (2 fixes)**
