"""Load Synthea CSV exports into typed DataFrames."""
from pathlib import Path
import pandas as pd

DATE_COLS = {
    "patients": ["BIRTHDATE", "DEATHDATE"],
    "conditions": ["START", "STOP"],
    "observations": ["DATE"],
    "medications": ["START", "STOP"],
    "encounters": ["START", "STOP"],
    "procedures": ["START", "STOP"],
}

# Force string dtype for columns where pandas would otherwise infer float64
# from numeric SNOMED/LOINC/RxNorm codes — `.astype(str)` on float gives "X.0"
# which silently breaks code-equality matching.
STR_COLS = {
    "conditions": ["CODE"],
    "observations": ["CODE", "VALUE"],
    "medications": ["CODE"],
    "procedures": ["CODE"],
}


def load_synthea(synthea_csv_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load the Synthea CSVs we use. Parses date columns; lowercases column names.

    Returns dict keyed by table name: patients, conditions, observations,
    medications, encounters, procedures.
    """
    synthea_csv_dir = Path(synthea_csv_dir)
    out = {}
    for name, dates in DATE_COLS.items():
        dtype = {c: "string" for c in STR_COLS.get(name, [])}
        df = pd.read_csv(synthea_csv_dir / f"{name}.csv", low_memory=False, dtype=dtype)
        for col in dates:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce", utc=True).dt.tz_localize(None)
        df.columns = [c.lower() for c in df.columns]
        out[name] = df
    return out
