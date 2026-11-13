"""Owner: Member 2 (Data preparation).
Everyone imports these functions, so keep the names and return types below stable.
Fill in each TODO yourself and be ready to explain every line in the presentation."""
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer

# Support both direct import and module import
try:
    from config import DATA_PATH, TARGET, SEED, TEST_SIZE, POSITIVE_LABEL
except ImportError:
    from src.config import DATA_PATH, TARGET, SEED, TEST_SIZE, POSITIVE_LABEL


def load_data() -> pd.DataFrame:
    """Return the raw dataframe."""
    return pd.read_csv(DATA_PATH)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, handle impossible values (e.g. PCT outlier), fix types.
    Document every decision in the notebook and in report section 2.2."""
    df_clean = df.copy()
    # Strip whitespace from column names
    df_clean.columns = df_clean.columns.str.strip()

    # Medical outlier fix: PCT > 10% is data entry decimal error (234.0 -> 0.234)
    if "PCT(%)" in df_clean.columns:
        df_clean.loc[df_clean["PCT(%)"] > 10.0, "PCT(%)"] = df_clean.loc[df_clean["PCT(%)"] > 10.0, "PCT(%)"] / 1000.0

    # Remove exact duplicate rows
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
    return df_clean


def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return X_train, X_test, y_train, y_test (stratified, using SEED and TEST_SIZE).
    y must be 1 for positive and 0 for negative."""
    target_col = TARGET.strip()
    X = df.drop(columns=[target_col])
    
    # Map target: positive -> 1, negative -> 0
    y = (df[target_col].str.strip().str.lower() == POSITIVE_LABEL.lower()).astype(int)

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )


def build_preprocessor() -> ColumnTransformer:
    """Return an sklearn ColumnTransformer (encode Gender, scale numeric columns).
    Models must use it inside a Pipeline so scaling/resampling happens only on training folds."""
    categorical_cols = ["Gender"]
    numeric_cols = [
        "Age",
        "Hemoglobin(g/dl)",
        "Neutrophils(%)",
        "Lymphocytes(%)",
        "Monocytes(%)",
        "Eosinophils(%)",
        "RBC",
        "HCT(%)",
        "MCV(fl)",
        "MCH(pg)",
        "MCHC(g/dl)",
        "RDW-CV(%)",
        "Total Platelet Count(/cumm)",
        "MPV(fl)",
        "PDW(%)",
        "PCT(%)",
        "Total WBC count(/cumm)",
    ]

    return ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), numeric_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="passthrough",
    )
