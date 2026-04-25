"""Clinical codes used by the cohort and feature modules.

Synthea emits SNOMED-CT for conditions, RxNorm for medications, LOINC for
observations. Codes here are the ones I've confirmed appear in Synthea output.
"""

CKD_STAGE = {
    "1": "431855005",
    "2": "431856006",
    "3": "433144002",
    "4": "431857002",
    "5": "433146009",
    "esrd": "46177005",
}

PROGRESSION_CONDITION_CODES = {
    CKD_STAGE["4"],
    CKD_STAGE["5"],
    CKD_STAGE["esrd"],
    "698306007",  # awaiting kidney transplant
    "161665007",  # history of renal transplant
}

DIABETIC_NEPHROPATHY = "127013003"

LOINC = {
    "egfr": "33914-3",
    "creatinine": "2160-0",
    "bun": "6299-2",
    "albumin": "1751-7",
    "hemoglobin": "718-7",
    "sbp": "8480-6",
    "dbp": "8462-4",
    "hba1c": "4548-4",
    "glucose": "2345-7",
    "total_cholesterol": "2093-3",
    "ldl": "18262-6",
    "hdl": "2085-9",
    "bmi": "39156-5",
}

COMORBIDITIES = {
    "diabetes": {"44054006", "15777000"},                   # T2DM, prediabetes
    "hypertension": {"38341003", "59621000"},               # HTN, essential HTN
    "heart_failure": {"84114007", "88805009"},              # HF, chronic CHF
    "cad": {"53741008", "22298006", "399211009"},           # CAD, MI, hist of MI
    "stroke": {"230690007"},
    "obesity": {"162864005", "408512008"},                  # BMI 30+, body mass index 30+
    "copd": {"185086009", "87433001"},
    "anemia": {"271737000"},
    "smoker": {"449868002", "266919005"},                   # current/never
}

# Substring match against medications.DESCRIPTION (case-insensitive)
MED_KEYWORDS = {
    "acei_arb": ["lisinopril", "enalapril", "captopril", "ramipril",
                 "losartan", "valsartan", "irbesartan", "olmesartan", "candesartan"],
    "diuretic": ["furosemide", "hydrochlorothiazide", "chlorthalidone",
                 "spironolactone", "bumetanide", "torsemide"],
    "nsaid": ["ibuprofen", "naproxen", "diclofenac", "celecoxib", "meloxicam"],
    "statin": ["atorvastatin", "simvastatin", "rosuvastatin", "pravastatin"],
    "sglt2": ["empagliflozin", "dapagliflozin", "canagliflozin", "ertugliflozin"],
    "metformin": ["metformin"],
    "insulin": ["insulin"],
    "beta_blocker": ["metoprolol", "atenolol", "carvedilol", "bisoprolol", "propranolol"],
}
