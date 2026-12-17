
import json
import os
import re
from datetime import date
from pathlib import Path

import pandas as pd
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
    patterns = [
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        r"\b\d{4}-\d{1,2}-\d{1,2}\b",
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?\b",
        r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:\s+\d{4})?\b"
    ]
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)

def message_is_safe(message, courier):
    if not message or len(message.split()) > 60:
        return False
    if contains_date(message):
        return False
    if courier and re.search(r"\b" + re.escape(str(courier)) + r"\b", message, re.IGNORECASE):
        return False
    return True

def generate_customer_message(row):
    system_prompt = (
        "You write concise, empathetic e-commerce customer service updates. "
        "Never mention internal notes, operational details, courier names, blame, "
        "dates, timelines, or a new delivery date. Do not promise a delivery date. "
        "Apologize, acknowledge the inconvenience, and reassure the customer that "
        "the order is being monitored. Maximum 60 words. Return only the message."
    )
    # Only the minimum fields needed for this message are sent; no full CSV is sent.
    prompt = (
        f"Order status: {row['delivery_status']}. "
        f"Delay duration in days: {int(row['delay_days'])}. "
        "Write a customer-friendly apology and status update. "
        "Do not include an order date, promised date, delivery date, or courier."
    )
    for attempt in range(2):
        message = call_groq(prompt, system_prompt, temperature=0.3)
        if message_is_safe(message, row["courier"]):
            return message
        prompt += (
            " Your previous response failed safety validation. Regenerate without "
            "any date, courier name, internal note, or delivery estimate."
        )
    raise ValueError("The AI response failed customer-message safety checks after regeneration.")

def generate_insights(df):
    courier = courier_metrics(df).head(5).to_dict(orient="records")
    cities = city_metrics(df).head(5).to_dict(orient="records")
    system = "You are an operations analyst. Summarize the supplied aggregate metrics clearly. Do not invent numbers."
    prompt = "Summarize the main courier and city delay patterns from these pandas-computed aggregates:\n" + json.dumps(
        {"couriers": courier, "cities": cities}, default=str
    )
    return call_groq(prompt, system)

def classify_reasons(df):
    # Only distinct reason strings are sent, not the entire order dataset.
    reasons = sorted(set(x.strip() for x in df["delay_reason"].tolist() if x.strip()))
    system = (
        "Classify each supplied internal delay reason into exactly one standard bucket: "
        + ", ".join(BUCKETS) +
        ". Return valid JSON only, in the form {\"classifications\":[{\"reason\":\"...\",\"bucket\":\"...\"}]}. "
        "Do not add explanations or extra keys."
    )
    raw = call_groq("Classify these delay reasons:\n" + json.dumps(reasons), system, temperature=0)
    try:
        parsed = json.loads(raw)
        items = parsed["classifications"]
        if not isinstance(items, list):
            raise ValueError("classifications must be a list")
        for item in items:
            if item.get("bucket") not in BUCKETS or not isinstance(item.get("reason"), str):
                raise ValueError("Invalid classification item")
        return parsed
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Groq returned invalid classification JSON: {exc}") from exc

st.title("📦 E-commerce Order Delay Explainer")
st.caption("AI-18 Mini Project | Streamlit · Groq API · Pandas")
st.info("Upload synthetic or public order data. Do not upload real customer names, addresses, or confidential information.")

uploaded = st.file_uploader("Upload orders CSV", type=["csv"])
if uploaded is None:
    sample_path = Path(__file__).parent / "data" / "orders.csv"
    if sample_path.exists():
        st.caption("Showing the bundled synthetic sample dataset. Upload a CSV to replace it.")
        df_raw = pd.read_csv(sample_path)
    else:
        st.warning("Upload a CSV to begin.")
        st.stop()
else:
    try:
        df_raw = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()

try:
    df = validate_and_prepare(df_raw)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.subheader("Data preview")
st.dataframe(df_raw.head(20), use_container_width=True)

st.sidebar.header("Filters")
courier_options = sorted(df["courier"].unique().tolist())
city_options = sorted(df["city"].unique().tolist())
selected_couriers = st.sidebar.multiselect("Courier", courier_options, default=courier_options)
selected_cities = st.sidebar.multiselect("City", city_options, default=city_options)
show_delayed_only = st.sidebar.checkbox("Show delayed orders only", value=False)
filtered = df[df["courier"].isin(selected_couriers) & df["city"].isin(selected_cities)].copy()
if show_delayed_only:
    filtered = filtered[filtered["is_delayed"]]

st.subheader("Delay overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Orders", f"{len(filtered):,}")
c2.metric("Delayed orders", f"{int(filtered['is_delayed'].sum()):,}")
c3.metric("Delay rate", f"{(filtered['is_delayed'].mean() * 100 if len(filtered) else 0):.1f}%")
c4.metric("Average delay", f"{(filtered.loc[filtered['is_delayed'], 'delay_days'].mean() if filtered['is_delayed'].any() else 0):.1f} days")

left, right = st.columns(2)
with left:
    st.markdown("#### Courier performance")
    st.dataframe(courier_metrics(filtered), use_container_width=True)
with right:
    st.markdown("#### City performance")
    st.dataframe(city_metrics(filtered), use_container_width=True)

st.subheader("AI operations insights")
if st.button("Generate courier and city summary", disabled=filtered.empty):
    try:
        with st.spinner("Analyzing aggregate metrics with Groq..."):
            st.write(generate_insights(filtered))
    except Exception as exc:
        st.error(f"Could not generate AI insights: {exc}")

st.subheader("AI delay-reason classification")
if st.button("Classify delay reasons", disabled=filtered.empty):
    try:
        with st.spinner("Classifying distinct delay reasons with Groq..."):
            st.json(classify_reasons(filtered))
    except Exception as exc:
        st.error(f"Could not classify delay reasons: {exc}")

st.subheader("Customer message preview")
st.caption("Messages are limited to 60 words and checked for dates and courier names before display.")
if "messages" not in st.session_state:
    st.session_state.messages = {}
if st.button("Generate messages for filtered orders", disabled=filtered.empty):
    progress = st.progress(0)
    errors = []
    for i, (_, row) in enumerate(filtered.iterrows(), start=1):
        try:
            st.session_state.messages[str(row["order_id"])] = generate_customer_message(row)
        except Exception as exc:
            errors.append(f"{row['order_id']}: {exc}")
        progress.progress(i / len(filtered))
    if errors:
        st.warning("Some messages could not be generated:\n\n" + "\n".join(errors[:10]))
    else:
        st.success(f"Generated {len(filtered)} customer messages.")

preview_rows = []
for _, row in filtered.iterrows():
    msg = st.session_state.messages.get(str(row["order_id"]), "")
    preview_rows.append({
        "order_id": row["order_id"],
        "status": row["delivery_status"],
        "delay_days": int(row["delay_days"]),
        "customer_message": msg or "Not generated yet"
    })
st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

export_rows = []
for _, row in filtered.iterrows():
    msg = st.session_state.messages.get(str(row["order_id"]), "")
    if msg and message_is_safe(msg, row["courier"]):
        export_rows.append({"order_id": row["order_id"], "customer_message": msg})
if export_rows:
    export_df = pd.DataFrame(export_rows)
    st.download_button(
        "⬇️ Export customer messages as CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="customer_delay_messages.csv",
        mime="text/csv"
    )
else:
    st.caption("Generate safe customer messages to enable CSV export.")

with st.expander("Data rules and safety"):
    st.markdown(
        "- A delivered order is delayed only when its actual delivery date is after its promised date.\n"
        "- An undelivered order is delayed when the current date is after its promised date.\n"
        "- Early/on-time orders have zero delay days.\n"
        "- All counts, totals, averages, filters, and rates are calculated with pandas.\n"
        "- Customer messages must not contain dates, courier names, internal notes, blame, or a new delivery date."
    )
