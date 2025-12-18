# src/data_prep.py

import pandas as pd
from src.features import add_domain_features

TARGET_COL = "fraud_bool"
TIME_COL = "month"
DROP_COLS = ['device_fraud_count']


SPECIAL_VALUE_CONFIG = {
    "device_distinct_emails_8w": {
        "values": [-1],
        "clip_min_to_zero": True,
    },
    "session_length_in_minutes": {
        "values": [-1],
        "clip_min_to_zero": True,
    },
    "bank_months_count": {
        "values": [-1],
        "clip_min_to_zero": True,
    },
    "current_address_months_count": {
        "values": [-1],
        "clip_min_to_zero": True,
    },
    "prev_address_months_count": {
        "values": [-1],
        "clip_min_to_zero": True,
    },
    "intended_balcon_amount": {
        "values": [-1],
        "clip_min_to_zero": True,
    }
}


def add_special_value_flags(data: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    For columns listed in `config`:
    - create binary flags for the specified coded values (e.g., `col_is_minus1`);
    - if `clip_min_to_zero=True`, clip the original column to be >= 0.

    This is useful for counters where negative values encode "missing / no history".
    """
    df = data.copy()

    for col, cfg in config.items():
        if col not in df.columns:
            continue

        values = cfg.get("values", [])
        clip_min_to_zero = cfg.get("clip_min_to_zero", False)

        for v in values:
            v_str = str(v).replace("-", "minus")
            flag_col = f"{col}_is_{v_str}"
            df[flag_col] = (df[col] == v).astype(int)
            # print(f"added coll {flag_col}")

        if clip_min_to_zero:
            df[col] = df[col].clip(lower=0)

    return df


def split_train_test_by_month(df: pd.DataFrame,
                              train_months: list[int],
                              val_months: list[int],
                              test_months: list[int]):
    """
    Split the dataset by `month` into train/val/test and return:
    X_train, X_val, X_test, y_train, y_val, y_test, train_months_series.
    """
    df_train = df[df[TIME_COL].isin(train_months)].copy()
    df_val = df[df[TIME_COL].isin(val_months)].copy()
    df_test = df[df[TIME_COL].isin(test_months)].copy()
    
    X_train = df_train.drop(columns=[TARGET_COL, TIME_COL] + DROP_COLS)
    train_months = df_train[TIME_COL]
    y_train = df_train[TARGET_COL]

    X_val = df_val.drop(columns=[TARGET_COL, TIME_COL] + DROP_COLS)
    y_val = df_val[TARGET_COL]
    
    X_test = df_test.drop(columns=[TARGET_COL, TIME_COL] + DROP_COLS)
    y_test = df_test[TARGET_COL]

    return X_train, X_val, X_test, y_train, y_val, y_test, train_months



def get_feature_groups(df: pd.DataFrame):
    """
    Return lists of numeric and categorical features for a prepared dataframe.

    - `cat_features`: all object/string columns present in `df`.
    - `num_features`: all remaining columns excluding the target and TIME_COL
      (in case it is still present).
    """
    cat_features = list(df.select_dtypes(include=["object"]).columns)

    num_features = [
        col for col in df.columns
        if col not in cat_features + [TARGET_COL, TIME_COL]
    ]

    return num_features, cat_features


def load_and_prepare_baf(path: str,
                         val_months: int,
                         test_months: int,
                         use_domain_features: bool = False):
    """
    End-to-end preparation:
    - load the CSV;
    - split into train/val/test by `month`;
    - add special-value flags (coded missingness);
    - optionally add domain features.

    Returns:
    X_train_prep, X_val_prep, X_test_prep, y_train, y_val, y_test, train_months_series.
    """
    df = pd.read_csv(path)
    months_sorted = sorted(df[TIME_COL].unique())
    
    TEST_MONTHS = months_sorted[-test_months:] if test_months > 0 else [] 
    VAL_MONTHS = months_sorted[-(val_months+test_months):-test_months] if val_months > 0 else []
    TRAIN_MONTHS = [m for m in months_sorted if m not in TEST_MONTHS+VAL_MONTHS]

    X_train, X_val, X_test, y_train, y_val, y_test, train_months = split_train_test_by_month(
        df,
        train_months=TRAIN_MONTHS,
        val_months=VAL_MONTHS,
        test_months=TEST_MONTHS,
    )

    X_train_prep = add_special_value_flags(X_train, SPECIAL_VALUE_CONFIG)
    X_val_prep = add_special_value_flags(X_val, SPECIAL_VALUE_CONFIG)
    X_test_prep = add_special_value_flags(X_test, SPECIAL_VALUE_CONFIG)

    
    if use_domain_features:
        X_train_prep = add_domain_features(X_train_prep)
        X_test_prep = add_domain_features(X_test_prep)

    return X_train_prep, X_val_prep, X_test_prep, y_train, y_val, y_test, train_months

