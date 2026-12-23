# Clinical Hypergraph Variable Specifications (HCND)

This document lists the complete clinical subsystem hyperedges, per-variable channel indices, raw units, and overlapping hyperedge memberships used in **Hypergraph-Constrained Neural Dynamics for Irregular Clinical Time-Series Forecasting**.

The corresponding machine-readable incidence configurations are provided in:
- `configs/HCND/hypergraphs/mimic_iv.yaml` (`N = 100` nodes, `|E| = 17` hyperedges, `45` multi-subsystem nodes)
- `configs/HCND/hypergraphs/physionet12.yaml` (`N = 36` nodes, `|E| = 9` hyperedges, `16` multi-subsystem nodes)

---

## 1. MIMIC-IV Clinical Hypergraph (`N = 100`, `|E| = 17`)

### 1.1 Clinical Subsystem Definitions

| Hyperedge | Size (`m_e`) | Clinical Subsystem |
| :--- | :---: | :--- |
| `e1` | 8 | Renal function and urine |
| `e2` | 16 | Electrolyte balance |
| `e3` | 9 | Acid-base status and oxygenation |
| `e4` | 11 | Glucose control and nutrition |
| `e5` | 9 | Erythrocyte function and oxygen delivery |
| `e6` | 7 | Coagulation and anticoagulation |
| `e7` | 11 | Leukocyte and infection response |
| `e8` | 7 | Hepatic and protein function |
| `e9` | 14 | Hemodynamics and resuscitation |
| `e10` | 6 | Antiinfective therapy |
| `e11` | 9 | Sedation and analgesia |
| `e12` | 12 | Gastrointestinal support and output |
| `e13` | 13 | Fluid and nutrition input |
| `e14` | 13 | Measured output and drainage |
| `e15` | 6 | Electrolyte replacement therapy |
| `e16` | 7 | Perioperative fluid, blood, and output |
| `e17` | 6 | Infusion carriers and diluents |

### 1.2 Per-Variable Channel Ordering, Raw Units, and Hyperedge Memberships

| Node | Clinical Variable | Raw Unit | Hyperedge Membership |
| :---: | :--- | :--- | :--- |
| `v1` | PO Intake | mL | `e4, e12, e13` |
| `v2` | Insulin - Regular | units | `e4` |
| `v3` | Solution | mL | `e9, e13, e17` |
| `v4` | OR Crystalloid Intake | mL | `e9, e13, e16` |
| `v5` | Cefazolin | dose | `e7, e10` |
| `v6` | Heparin Sodium (Prophylaxis) | dose | `e6` |
| `v7` | Hydromorphone (Dilaudid) | mg | `e11` |
| `v8` | Vancomycin | dose | `e7, e10` |
| `v9` | Pantoprazole (Protonix) | dose | `e12` |
| `v10` | Hydralazine | mg | `e9` |
| `v11` | NaCl 0.9% | mL | `e2, e9, e13, e17` |
| `v12` | Anion Gap | mEq/L | `e3` |
| `v13` | Bicarbonate | mmol/L (equivalent to mEq/L for bicarbonate) | `e2, e3` |
| `v14` | Calcium, Total | mg/dL | `e2` |
| `v15` | Chloride | mEq/L | `e2, e3` |
| `v16` | Creatinine | mg/dL | `e1` |
| `v17` | Glucose | mg/dL | `e4` |
| `v18` | Magnesium | mg/dL | `e2` |
| `v19` | Phosphate | mg/dL | `e2` |
| `v20` | Potassium | mEq/L | `e2` |
| `v21` | Sodium | mEq/L | `e2` |
| `v22` | Urea Nitrogen | mg/dL | `e1` |
| `v23` | Hematocrit | % | `e5` |
| `v24` | Hemoglobin | g/dL | `e5` |
| `v25` | MCH | pg | `e5` |
| `v26` | MCV | fL | `e5` |
| `v27` | Platelet Count | K/uL | `e6` |
| `v28` | RDW | % | `e5` |
| `v29` | Red Blood Cells | M/uL | `e5` |
| `v30` | White Blood Cells | K/uL | `e7` |
| `v31` | PT | s | `e6, e8` |
| `v32` | PTT | s | `e6` |
| `v33` | pH | dimensionless | `e3` |
| `v34` | Specific Gravity | dimensionless | `e1` |
| `v35` | Base Excess | mEq/L | `e3` |
| `v36` | Calculated Total CO2 | mEq/L | `e3` |
| `v37` | pCO2 | mmHg | `e3` |
| `v38` | pO2 | mmHg | `e3, e5` |
| `v39` | Lactate | mmol/L | `e3, e9` |
| `v40` | Void | mL | `e1, e14` |
| `v41` | OR EBL | mL | `e6, e9, e14, e16` |
| `v42` | OR Urine | mL | `e1, e14, e16` |
| `v43` | Foley | mL | `e1, e14` |
| `v44` | Emesis | mL | `e12, e14` |
| `v45` | Potassium Chloride | mEq | `e2, e15` |
| `v46` | Gastric Meds | mL | `e12` |
| `v47` | Heparin Sodium | units | `e6` |
| `v48` | Furosemide (Lasix) | mg | `e1, e9` |
| `v49` | Propofol | mg | `e11, e16` |
| `v50` | GT Flush | mL | `e4, e12, e13` |
| `v51` | Free Water | mL | `e4, e13` |
| `v52` | Piperacillin/Tazobactam (Zosyn) | dose | `e7, e10` |
| `v53` | Pre-Admission/Non-ICU Intake | mL | `e13` |
| `v54` | Dextrose 5% | mL | `e4, e13, e17` |
| `v55` | LR | mL | `e2, e9, e13` |
| `v56` | Norepinephrine | mg | `e9` |
| `v57` | Albumin | g/dL | `e8` |
| `v58` | Basophils | % | `e7` |
| `v59` | Eosinophils | % | `e7` |
| `v60` | Lymphocytes | % | `e7` |
| `v61` | Monocytes | % | `e7` |
| `v62` | Neutrophils | % | `e7` |
| `v63` | Alanine Aminotransferase (ALT) | IU/L | `e8` |
| `v64` | Alkaline Phosphatase | IU/L | `e8` |
| `v65` | Aspartate Aminotransferase (AST) | IU/L | `e8` |
| `v66` | Bilirubin, Total | mg/dL | `e8` |
| `v67` | Pre-Admission | mL | `e14` |
| `v68` | Acetaminophen-IV | mg | `e11` |
| `v69` | Magnesium Sulfate | g | `e2, e15` |
| `v70` | Insulin - Humalog | units | `e4` |
| `v71` | Insulin - Glargine | units | `e4` |
| `v72` | Fentanyl | mcg | `e11` |
| `v73` | Magnesium Sulfate (Bolus) | mL | `e2, e15` |
| `v74` | Fentanyl (Concentrate) | mcg | `e11` |
| `v75` | Calcium Gluconate | g | `e2, e15` |
| `v76` | K Phos | mmol | `e2, e15` |
| `v77` | Cefepime | dose | `e7, e10` |
| `v78` | Piggyback | mL | `e10, e13, e17` |
| `v79` | Morphine Sulfate | mg | `e11` |
| `v80` | Sterile Water | mL | `e13, e17` |
| `v81` | OR Cell Saver Intake | mL | `e5, e16` |
| `v82` | Phenylephrine | mg | `e9, e16` |
| `v83` | Nitroglycerin | mg | `e9` |
| `v84` | KCL (Bolus) | mL | `e2, e15` |
| `v85` | Albumin 5% | mL | `e8, e9, e13` |
| `v86` | Oral Gastric | mL | `e12, e14` |
| `v87` | Metoprolol | mg | `e9` |
| `v88` | Lorazepam (Ativan) | mg | `e11` |
| `v89` | D5 1/2NS | mL | `e2, e4, e13, e17` |
| `v90` | Straight Cath | mL | `e1, e14` |
| `v91` | TF Residual | mL | `e4, e12, e14` |
| `v92` | Packed Red Blood Cells | mL | `e5, e6, e9, e16` |
| `v93` | Dexmedetomidine (Precedex) | mg | `e11` |
| `v94` | Midazolam (Versed) | mg | `e11` |
| `v95` | Nasogastric | mL | `e12, e14` |
| `v96` | Pantoprazole (Protonix) Continuous | mg | `e12` |
| `v97` | Stool | mL | `e12, e14` |
| `v98` | Ceftriaxone | dose | `e7, e10` |
| `v99` | TF Residual Output | mL | `e4, e12, e14` |
| `v100` | Fecal Bag | mL | `e12, e14` |

> Note: In the processed MIMIC-IV benchmark configuration, `v65` retains the legacy key `Asparate Aminotransferase (AST)`.

---

## 2. PhysioNet'12 Clinical Hypergraph (`N = 36`, `|E| = 9`)

### 2.1 Clinical Subsystem Definitions

| Hyperedge | Size (`m_e`) | Clinical Subsystem |
| :--- | :---: | :--- |
| `e1` | 9 | Hemodynamics and systemic perfusion |
| `e2` | 7 | Ventilation and oxygenation |
| `e3` | 7 | Renal function and fluid-electrolyte balance |
| `e4` | 7 | Acid-base and electrolyte regulation |
| `e5` | 6 | Hepatic, protein, and lipid chemistry |
| `e6` | 4 | Hematology and inflammatory response |
| `e7` | 4 | Metabolic stress |
| `e8` | 6 | Bedside severity and organ-support state |
| `e9` | 7 | Myocardial injury and circulation |

### 2.2 Per-Variable Channel Ordering, Raw Units, and Hyperedge Memberships

| Node | Clinical Variable | Raw Unit | Hyperedge Membership |
| :---: | :--- | :--- | :--- |
| `v1` | Albumin | g/dL | `e5` |
| `v2` | ALP (alkaline phosphatase) | IU/L | `e5` |
| `v3` | ALT (alanine transaminase) | IU/L | `e5` |
| `v4` | AST (aspartate transaminase) | IU/L | `e5` |
| `v5` | Bilirubin | mg/dL | `e5` |
| `v6` | BUN (blood urea nitrogen) | mg/dL | `e3` |
| `v7` | Cholesterol | mg/dL | `e5` |
| `v8` | Creatinine | mg/dL | `e3` |
| `v9` | DiasABP (invasive diastolic arterial pressure) | mmHg | `e1, e9` |
| `v10` | FiO2 (fractional inspired oxygen) | proportion | `e2` |
| `v11` | GCS (Glasgow Coma Scale) | score | `e8` |
| `v12` | Glucose | mg/dL | `e7` |
| `v13` | HCO3 (serum bicarbonate) | mmol/L | `e3, e4, e7` |
| `v14` | HCT (hematocrit) | % | `e6` |
| `v15` | HR (heart rate) | beats/min | `e1, e9` |
| `v16` | K (serum potassium) | mEq/L | `e3, e4` |
| `v17` | Lactate | mmol/L | `e1, e4, e7, e9` |
| `v18` | Mg (serum magnesium) | mmol/L | `e3, e4` |
| `v19` | MAP (invasive mean arterial pressure) | mmHg | `e1, e8, e9` |
| `v20` | MechVent (mechanical ventilation) | binary | `e2, e8` |
| `v21` | Na (serum sodium) | mEq/L | `e3, e4` |
| `v22` | NIDiasABP (noninvasive diastolic arterial pressure) | mmHg | `e1` |
| `v23` | NIMAP (noninvasive mean arterial pressure) | mmHg | `e1` |
| `v24` | NISysABP (noninvasive systolic arterial pressure) | mmHg | `e1` |
| `v25` | PaCO2 (arterial carbon-dioxide pressure) | mmHg | `e2, e4` |
| `v26` | PaO2 (arterial oxygen pressure) | mmHg | `e2` |
| `v27` | pH (arterial) | dimensionless | `e2, e4` |
| `v28` | Platelets | cells/nL | `e6` |
| `v29` | RespRate (respiratory rate) | breaths/min | `e2, e8` |
| `v30` | SaO2 (hemoglobin oxygen saturation) | % | `e2, e8` |
| `v31` | SysABP (invasive systolic arterial pressure) | mmHg | `e1, e9` |
| `v32` | Temp (temperature) | deg C | `e6, e7, e8` |
| `v33` | TropI (troponin I) | ug/L | `e9` |
| `v34` | TropT (troponin T) | ug/L | `e9` |
| `v35` | Urine output | mL | `e1, e3` |
| `v36` | WBC (white blood cell count) | cells/nL | `e6` |
