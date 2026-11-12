"""Owner: Member 2 (Data preparation).
Everyone imports these functions, so keep the names and return types below stable.
Fill in each TODO yourself and be ready to explain every line in the presentation."""
import pandas as pd
from config import DATA_PATH, TARGET, SEED, TEST_SIZE


def load_data() -> pd.DataFrame:
    """Return the raw dataframe."""
    # TODO
    raise NotImplementedError


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, handle impossible values (e.g. PCT outlier), fix types.
    Document every decision in the notebook and in report section 2.2."""
    # TODO
    raise NotImplementedError


def split_data(df: pd.DataFrame):
    """Return X_train, X_test, y_train, y_test (stratified, using SEED and TEST_SIZE).
    y must be 1 for positive and 0 for negative."""
    # TODO
    raise NotImplementedError


def build_preprocessor():
    """Return an sklearn ColumnTransformer (encode Gender, scale numeric columns).
    Models must use it inside a Pipeline so scaling/resampling happens only on training folds."""
    # TODO
    raise NotImplementedError
