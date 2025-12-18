# src/features.py
import numpy as np
import pandas as pd


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    A controlled set of domain feature hypotheses.
    If required columns are missing, the feature is not created.
    """
    data = df.copy()

    def clip0(s):
        return s.clip(lower=0)

    def log1p_clip0(s):
        return np.log1p(clip0(s))

    def logratio(a, b):
        # log((a+1)/(b+1)) in log space
        return (log1p_clip0(a) - log1p_clip0(b)).astype("float32")

    created = []

    # --- heavy-tail: log1p ---
    if "proposed_credit_limit" in data.columns:
        data["log1p_proposed_credit_limit"] = log1p_clip0(data["proposed_credit_limit"]).astype("float32")
        created.append("log1p_proposed_credit_limit")

    if "session_length_in_minutes" in data.columns:
        data["log1p_session_length_in_minutes"] = log1p_clip0(data["session_length_in_minutes"]).astype("float32")
        created.append("log1p_session_length_in_minutes")

    # --- ratios / normalizations ---
    if {"credit_risk_score", "proposed_credit_limit"}.issubset(data.columns):
        data["limit_to_risk_ratio"] = logratio(
            data["proposed_credit_limit"],
            data["credit_risk_score"] - min(data["credit_risk_score"]),
        ).astype("float32")
        created.append("limit_to_risk_ratio")

    if {"bank_branch_count_8w", "zip_count_4w"}.issubset(data.columns):
        data["bank_branch_per_zip"] = logratio(data["bank_branch_count_8w"], data["zip_count_4w"])
        created.append("bank_branch_per_zip")

    if {"bank_branch_count_8w", "bank_months_count"}.issubset(data.columns):
        data["branch_per_bank_month"] = logratio(data["bank_branch_count_8w"], data["bank_months_count"])
        created.append("branch_per_bank_month")

    if {"prev_address_months_count", "current_address_months_count"}.issubset(data.columns):
        data["prev_to_curr_addr_month"] = logratio(data["prev_address_months_count"], data["current_address_months_count"])
        created.append("prev_to_curr_addr_month")

    if {"zip_count_4w", "current_address_months_count"}.issubset(data.columns):
        data["zip_per_curr_addr_month"] = logratio(data["zip_count_4w"], data["current_address_months_count"])
        created.append("zip_per_curr_addr_month")

    if {"intended_balcon_amount", "income"}.issubset(data.columns):
        data["limit_to_bal"] = logratio(data["intended_balcon_amount"], data["income"])
        created.append("limit_to_bal")

    # --- suspicious combo flag ---
    if {"email_is_free", "phone_home_valid", "phone_mobile_valid"}.issubset(data.columns):
        data["free_email_and_no_phones"] = (
            (data["email_is_free"] == 1) &
            (data["phone_home_valid"] == 0) &
            (data["phone_mobile_valid"] == 0)
        ).astype("int8")
        created.append("free_email_and_no_phones")

    # protect against inf/-inf
    data = data.replace([np.inf, -np.inf], np.nan)

    # store a list of created features for convenient printing (does not affect the pipeline)
    data.attrs["created_domain_features"] = created
    return data
