import json
import os
import re
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(page_title="Order Delay Explainer", page_icon="📦", layout="wide")

REQUIRED_COLUMNS = [
    "order_id", "city", "courier", "order_date",
    "promised_date", "delivered_date", "delay_reason"
]
BUCKETS = [
    "Weather", "Logistics", "High Order Volume", "Address/Delivery Access",
    "Inventory", "Operational", "Other"
]

def get_api_key():
    try:
        return st.secrets.get("GROQ_API_KEY", "") or os.getenv("GROQ_API_KEY", "")
    except Exception:
        return os.getenv("GROQ_API_KEY", "")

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
    result["delivery_status"] = result["delivered_date"].apply(
        lambda x: "Delivered" if pd.notna(x) else "In transit"
    )
    result["delay_reason"] = result["delay_reason"].fillna("").astype(str)
    result["city"] = result["city"].fillna("Unknown").astype(str)
    result["courier"] = result["courier"].fillna("Unknown").astype(str)
    return result

def courier_metrics(df):
    return (df.groupby("courier", dropna=False)
            .agg(total_orders=("order_id", "count"),
                 delayed_orders=("is_delayed", "sum"),
                 average_delay_days=("delay_days", "mean"))
            .assign(delay_rate=lambda x: x["delayed_orders"] / x["total_orders"] * 100)
            .reset_index()
            .sort_values(["delay_rate", "delayed_orders"], ascending=False))

def city_metrics(df):
    return (df.groupby("city", dropna=False)
            .agg(total_orders=("order_id", "count"),
                 delayed_orders=("is_delayed", "sum"),
                 average_delay_days=("delay_days", "mean"))
            .assign(delay_rate=lambda x: x["delayed_orders"] / x["total_orders"] * 100)
            .reset_index()
            .sort_values(["delay_rate", "delayed_orders"], ascending=False))

def groq_client():
    key = get_api_key()
    if not key:
        raise RuntimeError("Groq API key not found. Add GROQ_API_KEY to .env or Streamlit secrets.")
    return Groq(api_key=key)

def call_groq(prompt, system_prompt, model="openai/gpt-oss-120b", temperature=0.2):
    client = groq_client()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()

def contains_date(text):