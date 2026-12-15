
import re
from datetime import date
import pandas as pd

REQUIRED_COLUMNS = ["order_id", "city", "courier", "order_date", "promised_date", "delivered_date", "delay_reason"]

def validate_and_prepare(df, today=None):
    if df is None or df.empty:
        raise ValueError("The uploaded CSV is empty.")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))
    result = df[REQUIRED_COLUMNS].copy()
    if result["order_id"].isna().any() or result["order_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Every row must have an order_id.")
    for col in ["order_date", "promised_date", "delivered_date"]:
        result[col] = pd.to_datetime(result[col], errors="coerce")
    if result["order_date"].isna().any() or result["promised_date"].isna().any():
        raise ValueError("order_date and promised_date must contain valid dates.")
    if (result["promised_date"] < result["order_date"]).any():
        raise ValueError("promised_date cannot be earlier than order_date.")
    today = pd.Timestamp(today or date.today())
    effective_date = result["delivered_date"].fillna(today)
    result["delay_days"] = (effective_date.dt.normalize() - result["promised_date"].dt.normalize()).dt.days.clip(lower=0)
    result["is_delayed"] = result["delay_days"] > 0
    result["delivery_status"] = result["delivered_date"].apply(lambda x: "Delivered" if pd.notna(x) else "In transit")
    result["delay_reason"] = result["delay_reason"].fillna("").astype(str)
    result["city"] = result["city"].fillna("Unknown").astype(str)
    result["courier"] = result["courier"].fillna("Unknown").astype(str)
    return result

def courier_metrics(df):
    return (df.groupby("courier").agg(total_orders=("order_id","count"), delayed_orders=("is_delayed","sum"), average_delay_days=("delay_days","mean"))
            .assign(delay_rate=lambda x: x.delayed_orders / x.total_orders * 100).reset_index())

def city_metrics(df):
    return (df.groupby("city").agg(total_orders=("order_id","count"), delayed_orders=("is_delayed","sum"), average_delay_days=("delay_days","mean"))
            .assign(delay_rate=lambda x: x.delayed_orders / x.total_orders * 100).reset_index())

def contains_date(text):
    patterns = [r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", r"\b\d{4}-\d{1,2}-\d{1,2}\b",
                r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?\b"]
    return any(re.search(p, text, re.I) for p in patterns)

def message_is_safe(message, courier):
    if not message or len(message.split()) > 60 or contains_date(message):
        return False
    return not (courier and re.search(r"\b" + re.escape(str(courier)) + r"\b", message, re.I))
