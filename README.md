# ECHO: Great Britain electricity price intelligence

ECHO forecasts Britain's hourly wholesale electricity price for tomorrow with a likely range, finds the hours where the
real price was far from the forecast, and explains what the evidence does and doesn't say about why. A Streamlit
dashboard, written so a non-expert can follow it, shows all of it. A scheduled job keeps it updated every day.

A flag means "unusual compared with the forecast". It never means "caused by". Briefings say "consistent with" and say
plainly when no documented reason was found.

https://ssko-echo.streamlit.app/

## The project in three stages

The project was built in this order, and the repository follows it.

| Stage | What it does | Data | Where |
|-------|--------------|------|-------|
| **1. Research** | Develop the forecasting and unusual-hour method: baselines, gradient boosting, walk-forward testing, flags | Open Power System Data, GB day-ahead auction price, 2015 to Sep 2020 | `notebooks/`, `echo_outputs/` |
| **2. Explain** | An LLM agent with tools and document search writes a checked briefing for each unusual event | The 2020 events from stage 1 | `src/*.py`, `briefings/` |
| **3. Live** | Apply the method to current data: forecast tomorrow with a range, replay every past day, study the surprises, update daily | Elexon Insights API, Market Index Price, 2022 to today | `src/live/`, `run_live.py`, `live_outputs/` |

The dashboard has four views: **Live forecast** (tomorrow, with a track record), **Past prices** (stage 3 analysis of every
day since March 2022), **Method study** (stage 1 and 2 on the 2020 data, with the AI briefings) and **About**.
The two price series are different (an auction price and a traded-price index), so their numbers are not comparable.

## What I found

**Stage 1 (2019 to Sep 2020, tested walk-forward).** A gradient-boosting model was 17 to 18% more accurate than "same
hour yesterday".

| Year | Model MAE £/MWh | "Same hour yesterday" MAE | Bias | Flag rate |
|------|-----------------|---------------------------|------|-----------|
| 2019 | 4.46 | 5.38 | -0.29 | 1.0% |
| 2020 (to Sep) | 5.09 | 6.19 | -1.74 | 2.9% |

**Stage 3 (live data), and the part I would want a reviewer to read.** The same kind of model did **not** carry over.
On recent prices (a 90-day walk-forward from 1 Oct 2026), every trained model was beaten by simple rules:

| Forecast | MAE £/MWh |
|----------|-----------|
| Average of "same hour 2 days ago" and "7-day average at that hour" (**used live**) | 35.6 |
| 7-day average at that hour | 36.8 |
| Same hour 2 days ago | 39.6 |
| Best gradient-boosting setup | 45.8 |

Prices swing by £100 or more and shift level within weeks, and past prices alone carry little signal beyond a recent
average, so the models mostly added noise. The live forecast is therefore **a simple rule plus a measured range**: the
range is the 10th to 90th percentile of the rule's own errors over the last 60 days, separately for night, day,
evening-peak and late hours. In the 90-day rehearsal it held 79% of real prices (target 80%).
The trained-model code is kept in `src/live/model.py`; it is the option to revisit when better inputs are available.

**Past prices analysis (every day since March 2022, forecast the way the live job does).** The rule is 12.4% closer than
"same as 2 days ago" overall and better in each year. 289 unusual events were found. The 2026 range held 75% of prices,
below target: volatility rose and a 60-day calibration lags behind it.

**Wind.** Of the 344 unusually expensive hours, 66% had wind below 70% of normal, against 35% of all hours. That is
consistent with low wind pushing prices above the forecast. The forecast has no wind input, which is why adding
day-ahead wind and demand forecasts is the main next step.

## How it works

```
Stage 1   notebook -> echo_outputs/{hourly,events,metrics}   (2019 to 2020 study)
Stage 2   docs/ -> chunk -> embed -> search      src/tools.py  <-  src/agent.py  ->  src/rag.py
          LLM tool-calling loop  ->  src/verify.py checks numbers and quotes  ->  briefings/*.json
Stage 3   Elexon API -> data/mid_hourly.csv, data/drivers_hourly.csv
          run_live.py -> forecast tomorrow + range -> live_outputs/forecast_log.csv (written once, never edited)
                      -> score past forecasts      -> live_outputs/scoreboard.csv
                      -> 90-day rehearsal          -> live_outputs/backtest.csv
                      -> past-prices analysis      -> live_outputs/analysis/{hourly,events,metrics}
          GitHub Actions runs it daily at 07:30 UTC and commits the results
dashboard.py reads files only: no API calls, no keys
```

**No peeking.** Every feature for an hour uses prices at least 48 hours older (a forecast is made on the morning of the
day before, when the last complete day is two days back). This is tested: the tests corrupt prices the forecast must not
see and check that the forecast does not move, and that the test fails when it should.

**Unusual hours (stage 3).** An hour is flagged when its miss is at least k times the typical miss of the previous four
weeks. k is the smallest bar that flags at most 3% of hours (k=4 on the current data). Neighbouring flagged hours are
merged into events.

**Wind, solar and demand** are actual outturn figures, used only to describe what the grid looked like when a surprise
happened. They are not inputs to the forecast: actual wind is not known the day before, so using it to predict would be
peeking. Demand is compared with its usual level for that hour, not with the grid operator's forecast.

**Agent and verification (stage 2).** The model can call `get_forecast`, `get_events`, `get_context`, `get_metrics` and
`search_documents`. Documents are chunked (about 150 words), embedded with Gemini embeddings, filtered by date and cut
off at a calibrated similarity score. Every number in a briefing must match a tool result, and every quotation of five
or more words must appear word for word in a retrieved document. This catches copied-wrong numbers and invented quotes.
It does not catch a wrong unit or a wrong explanation, and the dashboard says so beside each briefing.

## Repository map

```
notebooks/echo_price_forecast.ipynb   stage 1
echo_outputs/                         stage 1 results (hourly, events, metrics)
src/tools.py agent.py rag.py llm_gemini.py verify.py     stage 2
fetch_docs.py generate_briefings.py run_demo.py          stage 2 scripts; briefings/ holds the saved briefings
src/live/elexon.py       prices from the Elexon API (retries, 7-day chunks, volume-weighted hourly price)
src/live/drivers.py      wind, solar and demand history
src/live/features.py     the leakage-safe feature table
src/live/model.py        the rule-plus-range forecast, and the trained-model option
src/live/pipeline.py     the daily job
src/live/analysis.py     replay of every past day, flags, events, metrics
src/live/experiment.py   compares rule variants and models on the last 90 days
src/live/diagnose.py     data checks used while investigating the weak model results
run_live.py              command line for the daily job
generate_briefings.py    runs the agent offline and saves each briefing with its step-by-step trace
src/ask.py               document Q&A: search, refuse without evidence, cited and fact-checked answer
tests/                   16 tests with a fake Elexon server and synthetic prices (no internet)
data/                    saved price, wind and demand history (small, committed so the daily job can extend it)
live_outputs/            everything the dashboard reads for the live views
dashboard.py             the Streamlit app
.github/workflows/daily_forecast.yml   daily schedule
```

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows PowerShell; macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt    # everything; requirements.txt is the lean set the hosted dashboard uses

python run_live.py                     # first run downloads history (a few minutes): forecast, score, rehearsal, analysis
python -m src.live.analysis            # rebuild the past-prices analysis from saved data, no downloads
python -m src.live.experiment          # re-run the rule-versus-model comparison
python -m pytest tests -q
streamlit run dashboard.py
```

For the 2020 study and briefings: run the notebook once, put `GEMINI_API_KEY=...` in `.env`, then `python fetch_docs.py`,
`python run_demo.py`, and `python generate_briefings.py --n 6`. The dashboard works without any of this; the saved briefings
are committed.

## Limitations

- The live forecast has no wind, demand, gas, carbon or outage inputs. The wind finding above says this is where the
  missing signal probably is, but that is not yet tested as a forecast input.
- The range was too narrow in 2026 (75% coverage against an 80% target).
- On bank holidays the rule runs high on average (about £10 over 45 days of holidays), but the median gap is small, so I
  have not adjusted for it.
- Past-prices events have no AI briefings yet: they need public documents from 2022 onwards. Briefings exist only for the
  2020 events in the Method study view.
- The live series is the Market Index Price, an index of traded prices. It is not the day-ahead auction price.
- Not trading advice. This demonstrates a method.

## Next steps

1. Use the day-ahead wind and demand forecasts (published around 16:45 to 17:45 UTC the evening before) as inputs and test
   point-in-time whether they beat the rule. This needs the daily job to move to the evening.
2. Write briefings for the live events from 2022-onwards documents.
3. Compare regularised linear models, Prophet and ARIMA against the rule.

## Deploying

The dashboard runs on Streamlit Community Cloud from `requirements.txt` and needs no API key. It reads `live_outputs/`,
`echo_outputs/` and `briefings/`, which are committed. The daily GitHub Actions job commits fresh `data/` and
`live_outputs/` files each morning, and the hosted app picks them up. Never commit `.env`. (Vercel is not a good fit:
it runs short-lived serverless functions and Streamlit needs a long-running server.)

## Data and sources

Live prices, wind, solar and demand: Elexon Insights API. *Contains BMRS data © Elexon Limited copyright and database
right.* 2020 study: Open Power System Data, `time_series` package (GB columns). Documents for the briefings: Drax
Electric Insights quarterly reports (Q1 to Q3 2020), NESO "Britain's Electricity Explained" (May 2020), Ofgem on
wholesale prices.
