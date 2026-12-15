# AI-18: E-commerce Order Delay Explainer

A Streamlit application that identifies delayed e-commerce orders, computes courier/city delay metrics with pandas, and uses the Groq API to draft safe customer updates and classify internal delay reasons.

## Features

- Upload and preview a CSV with `st.file_uploader` and `st.dataframe`.
- Validate required columns and reject empty/invalid datasets.
- Compute delay days, delayed-order counts, delay rates, and averages using pandas.
- Dashboard and filters for courier, city, and delayed-only orders.
- Groq-generated customer apology/status messages (maximum 60 words).
- Groq summary of courier and city patterns based on pandas aggregates.
- Groq classification of distinct internal delay notes into standard JSON buckets.
- CSV export of generated customer messages.
- Customer-message safety validation: no dates, courier names, internal notes, blame, or new delivery dates; unsafe output is rejected and regenerated once.

## Dataset and source

`data/orders.csv` is a synthetic dataset with 150 rows. It was generated for this assignment; it contains no customer names or addresses. It includes early, on-time, late, overdue-undelivered, and not-yet-due-undelivered examples.

Required columns:

| Column | Description |
|---|---|
| `order_id` | Unique order ID |
| `city` | Delivery city |
| `courier` | Courier partner |
| `order_date` | Date ordered |
| `promised_date` | Promised delivery date |
| `delivered_date` | Actual delivery date; blank if not delivered |
| `delay_reason` | Short internal operational note |

## Setup

Python 3.10+ is recommended.

1. Create and activate a virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your own Groq API key:

   ```env
   GROQ_API_KEY=your_actual_key
   ```

   Alternatively, add `GROQ_API_KEY` to Streamlit Community Cloud app Secrets. Never commit `.env` or secrets.

4. Run:

   ```bash
   streamlit run app.py
   ```

The app opens with the bundled sample CSV. Upload another CSV to replace it.

## AI workflow and prompts

All LLM calls use the Groq API through the official `groq` Python client. Model used: `llama-3.3-70b-versatile`.

- **Customer messages:** sends only delivery status and delay duration for one order. The prompt asks for a concise apology and reassurance, with no dates, courier, internal notes, blame, or delivery estimate. `prompts/customer_message.txt`.
- **Operations summary:** sends only top-five courier and city aggregate records computed by pandas. `prompts/operations_summary.txt`.
- **Reason classification:** sends only distinct delay-reason strings and requests a JSON object with standard buckets. `prompts/reason_classification.txt`.

The full CSV is never sent to the LLM. All counts, totals, averages, rates, and filtering are pandas calculations.

## Delay calculation

- Delivered order: `max(0, delivered_date - promised_date)` in days.
- Undelivered order: `max(0, today - promised_date)` in days.
- A positive value means delayed. Early and on-time orders have zero delay days.

## Testing and improvement

Run:

```bash
python -m unittest discover -s tests -v
```

See `test-log.md` for the recorded result and test cases. The prompt improvement explicitly bans dates, timelines, courier names, operational details, blame, and delivery promises. Unsafe generated output is rejected and retried once. The automated test suite validates local calculations and safety checks; live Groq responses require a configured API key and have not been claimed as tested.

## Responsible AI and privacy

- Use synthetic/public data only. Do not upload real personal or confidential data.
- Keep customer names and addresses out of the dataset.
- Customer messages must be apologetic, not defensive.
- Do not expose internal notes, courier blame, dates, or a new delivery date.
- API keys must be stored in `.env` locally or Streamlit secrets in deployment.

## Deployment: Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create an app using `app.py` as the main file.
3. Add `GROQ_API_KEY` under app Settings → Secrets.
4. Deploy and verify the app using the sample CSV.
5. Add your deployed URL below.

Live app link: _Not deployed yet — add your Streamlit Community Cloud URL after deployment._

## Repository contents

- `app.py` — Streamlit UI and Groq workflow
- `logic.py` — reusable pandas calculations and message validation
- `requirements.txt` — dependencies
- `data/orders.csv` — 150-row synthetic sample
- `prompts/` — all prompts
- `tests/test_logic.py` — automated tests
- `test-log.md` — pass/fail record and prompt improvement
- `.env.example` — safe API-key template
