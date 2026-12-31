# ECHO: GB electricity price intelligence

ECHO forecasts next-day hourly day-ahead electricity prices for Great Britain from real historical data and flags hours
where the price was unusually far from the forecast. A Streamlit dashboard, written so a non-expert can follow it (plain-English summaries,
annotated charts, event cards, a glossary), shows forecasts, actual prices, demand and wind. An AI agent (an LLM that calls tools and searches public documents) writes a short briefing for each
anomaly: what happened, what the evidence supports, and what remains uncertain.

A flag means "unusual compared with the forecast". It never means "caused by". Briefings say "consistent with"
and say plainly when no documented reason was found.

## How it works

```
OPSD data (GB columns, hourly)
        |
notebooks/echo_price_forecast.ipynb      clean -> features -> baselines -> gradient boosting -> flags
        |  writes
echo_outputs/hourly.csv, events.csv, metrics.json
        |                                   docs/  (public reports, fetched by fetch_docs.py)
        |                                     |  chunk -> embed (Gemini) -> cosine search
src/tools.py  <--  src/agent.py  -->  src/rag.py  (search_documents)
 (forecast, events, context, metrics)   |  tool-calling loop with an LLM (src/llm_gemini.py)
                                        |  src/verify.py checks numbers and quotes against tool results
generate_briefings.py  -->  briefings/*.json
                                        |
dashboard.py  (reads files only; no API calls)
```

**Forecast.** Made at 09:00 UK time on the day before delivery, using only information available then (prices up to the
previous day plus calendar). HistGradientBoosting with absolute-error loss, retrained monthly (walk-forward).
2019 to Sep 2020 is the locked test period.

**Flags.** An hour is flagged when its miss is large relative to recent misses at the same hour of day. The bar is a
z-score set on 2019 so about 1% of hours are flagged. Neighbouring flagged hours are merged into events.

**Agent.** The model can call `get_forecast`, `get_events`, `get_context`, `get_metrics` and `search_documents`. Tool errors
are returned to the model as data, so it can correct itself. Documents are chunked (about 150 words), embedded with
Gemini embeddings (TF-IDF is the offline fallback), filtered by date window, and cut off at a similarity score calibrated
for the embedding model.

**Verification.** Every number in a briefing is matched to a tool result, and every quotation of five or more words must
appear word for word in a retrieved document. This catches copied-wrong numbers and invented quotes. It does not catch a
wrong unit or a wrong explanation, so the dashboard says so beside each briefing.

## Live forecast (tomorrow, with a range)

`run_live.py` runs the daily job: it downloads hourly prices from the free Elexon Insights API (Market Index Data), trains
three gradient-boosting models (10th, 50th and 90th percentile), **calibrates the range on recent days so that about 80% of
real prices should fall inside it**, forecasts tomorrow, and appends the forecast to `live_outputs/forecast_log.csv`. Each day's
forecast is written once, before the day happens, and never edited, so the live record cannot be flattered by hindsight. Past
forecasts are scored against the prices that actually happened (`scoreboard.csv`, `live_metrics.json`), and a 90-day "dress
rehearsal" (`backtest.csv`) gives accuracy figures from day one. A GitHub Actions workflow (`.github/workflows/daily_forecast.yml`)
runs it every morning and commits the results; the dashboard's **Tomorrow** tab reads them.

Design points: features only use prices at least 48 hours older than the hour being forecast (tested by corrupting later
prices and checking that no feature changes); the model trains on the most recent two years because price levels drift;
the range is judged by coverage (does it contain about 80% of outcomes?), not only by average error.
The live series is the Market Index Price, an index of traded prices, which is similar to but not the same as the day-ahead
auction price used in the 2020 analysis.

```bash
python -m src.live.elexon --probe   # first time: check the API connection and the data it returns
python run_live.py                  # download history, forecast tomorrow, score past forecasts, run the rehearsal
python -m pytest tests -q           # tests use a fake API and synthetic prices, no internet needed
```

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt   # includes streamlit
```

1. Run the notebook once; it writes `echo_outputs/`.
2. Put your Gemini key in `.env`:  `GEMINI_API_KEY=...`  (optional: `GEMINI_MODEL=gemini-3.5-flash-lite`).
3. Fetch the documents: `python fetch_docs.py`, then check them with `python fetch_docs.py --check`.
4. Try the agent: `python run_demo.py` (scripted stand-in, free) or `python run_demo.py --gemini "Why was the price so high on 15 September 2020?"`.
5. Write briefings: `python generate_briefings.py --n 6` (free-tier friendly; skips events already saved; `--stub` tests without an API).
6. Open the dashboard: `streamlit run dashboard.py`.

The dashboard works without steps 2 to 5; briefings just show how to create themselves.

## Results (test period, from `echo_outputs/metrics.json`)

| Year | Model MAE £/MWh | "Same hour yesterday" MAE | Bias | Flag rate |
|------|-----------------|---------------------------|------|-----------|
| 2019 | 4.46 | 5.38 | -0.29 | 1.0% |
| 2020 (to Sep) | 5.09 | 6.19 | -1.74 (prices below forecast) | 2.89% |

The model is about 17 to 18% more accurate than the simple rule, a real but modest gain. The dashboard's accuracy tab always reads the current `metrics.json`.

## Limitations

- No wind forecast, gas or carbon price, or plant outage data, which drive many spikes.
- Price levels drift between years and tree models cannot extrapolate beyond the training range.
- 2020 (COVID demand, windy weekends) is unusual, so its higher flag rate is not typical.
- No bank-holiday feature yet. Next step: evaluate it on rolling folds inside 2015 to 2018, because the 2019 to 2020 test period has been used.
- The document library is small, so "no documented reason found" is common and correct.
- Data ends on 30 Sep 2020. This is a retrospective tool, not a live forecast.

## Deploying a public demo

Vercel is not a good fit because it runs short-lived serverless functions and Streamlit needs a long-running Python
server. Use Streamlit Community Cloud or Hugging Face Spaces. Commit `echo_outputs/` and `briefings/` to the repo and the
dashboard needs no API key online. Never commit `.env`.

## Data and sources

Open Power System Data, `time_series` package (GB columns) for the 2020 analysis. Live prices: Elexon Insights API ("Contains BMRS data © Elexon Limited copyright and database right"). Documents: Drax Electric Insights quarterly reports (Q1 to
Q3 2020), NESO "Britain's Electricity Explained" (May 2020), Ofgem on wholesale prices.
