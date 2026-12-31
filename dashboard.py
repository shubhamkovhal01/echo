"""ECHO dashboard: can we predict tomorrow's GB electricity price, and what happened when we were surprised?

    streamlit run dashboard.py

Built so a non-expert (a manager, a CEO) can follow it: every number has a plain-English sentence beside it,
and the technical terms live in a glossary. It only reads files (echo_outputs/ from the notebook, briefings/ from
generate_briefings.py), never calls an API, and costs nothing to run.
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DEMAND_REF, DEMAND_EXPECT = "what the grid operator expected", "Grid operator's expectation"   # replaced per dataset below
SIZE_BARS = (50, 100)        # £ gap that makes a surprise "major" and "extreme" (replaced per dataset below)
TZ = "Europe/London"

# colours chosen to stay readable on both light and dark themes
ACTUAL, FORECAST, FLAG = "#f59e0b", "#4f9cf9", "#ef4444"
WIND, DEMAND, DEMAND_EXP = "#10b981", "#a78bfa", "#94a3b8"

alt.data_transformers.disable_max_rows()
st.set_page_config(page_title="ECHO: GB electricity price intelligence", layout="wide")

# Mobile: let metric cards wrap instead of cutting text with "...", and keep the page margins small.
st.markdown("""<style>
[data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p,
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] div {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
    overflow-wrap: anywhere; line-height: 1.25; }
@media (max-width: 640px) {
    [data-testid="stMetricValue"] { font-size: 1.5rem !important; }
    .block-container { padding-left: 0.9rem !important; padding-right: 0.9rem !important; padding-top: 2.5rem !important; }
    h1 { font-size: 1.6rem !important; }
}
</style>""", unsafe_allow_html=True)


# ---- data -------------------------------------------------------------------------------------------
@st.cache_data
def load_hourly(out_dir):
    df = pd.read_csv(Path(out_dir) / "hourly.csv")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["time_uk"] = df["time"].dt.tz_convert(TZ).dt.tz_localize(None)       # UK wall-clock time for display
    df["flag"] = df["flag"].astype(bool)
    df["bank_holiday"] = df["bank_holiday"].fillna("")
    return df


@st.cache_data
def load_events(out_dir):
    ev = pd.read_csv(Path(out_dir) / "events.csv")
    for col in ("start", "end"):
        ev[col] = pd.to_datetime(ev[col], utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
    ev["bank_holiday"] = ev["bank_holiday"].fillna("")
    return ev


@st.cache_data
def load_metrics(out_dir):
    return json.loads((Path(out_dir) / "metrics.json").read_text())


@st.cache_data(ttl=60)
def load_briefings(brief_dir):
    records = {}
    for path in sorted(Path(brief_dir).glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        records[record["start_uk"]] = record
    return records


LIVE_DIR = ROOT / "live_outputs"


@st.cache_data(ttl=300)
def load_live():
    """Everything the daily job writes. Any file may be missing before the first run, so each is optional."""
    live = {}
    for name in ("forecast_latest", "backtest", "scoreboard"):
        path = LIVE_DIR / f"{name}.csv"
        if path.exists():
            df = pd.read_csv(path)
            df["time_uk"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
            live[name] = df
    for name in ("live_metrics", "backtest_metrics", "live_meta"):
        path = LIVE_DIR / f"{name}.json"
        live[name] = json.loads(path.read_text()) if path.exists() else None
    return live


# ---- plain-English helpers ----------------------------------------------------------------------------
def ink():
    """Text colour that works on the current theme (mid-grey if the theme is not known yet)."""
    try:
        kind = st.context.theme.type
    except Exception:
        kind = None
    return {"dark": "#e5e7eb", "light": "#1f2937"}.get(kind, "#9ca3af")


def hour_label(t):
    return t.strftime("%a %d %b, ") + t.strftime("%I%p").lstrip("0").lower()


def money(x, signed=False):
    sign = ("+" if x >= 0 else "−") if signed else ("−" if x < 0 else "")
    return f"{sign}£{abs(x):,.0f}"


def size_of_surprise(miss):
    m, (major, extreme) = abs(miss), SIZE_BARS
    return "Extreme" if m >= extreme else "Major" if m >= major else "Notable"


SIZE_COLOUR = {"Extreme": "red", "Major": "orange", "Notable": "blue"}


def wind_phrase(v):
    pct = f"{v * 100:.0f}% of its normal level"
    if v < 0.6:
        return f"Very little wind power ({pct})"
    if v < 0.9:
        return f"Below-normal wind power ({pct})"
    if v <= 1.1:
        return f"Normal wind power ({pct})"
    return f"Plenty of wind power ({pct})"


def demand_phrase(actual, expected):
    if pd.isna(actual) or pd.isna(expected) or expected == 0:
        return "Demand figures not available"
    pct = (actual / expected - 1) * 100
    if abs(pct) < 2:
        return f"Demand was close to {DEMAND_REF}"
    return f"Demand was {abs(pct):.0f}% {'above' if pct > 0 else 'below'} {DEMAND_REF}"


def peak_row(hourly, event):
    rows = hourly[(hourly["time_uk"] >= event["start"]) & (hourly["time_uk"] <= event["end"])]
    return rows.loc[rows["miss"].abs().idxmax()]


def day_note(row):
    note = row["weekday"] + (f", bank holiday: {row['bank_holiday']}" if row["bank_holiday"] else "")
    return f"{note}. Typical miss in the previous four weeks: {money(row['typical'])}."


def headline(row):
    when = hour_label(row["time_uk"])
    if row["miss"] > 0:
        if row["forecast"] > 5:
            return (f"Price hit {money(row['price'])} on {when}. That is "
                    f"{row['price'] / row['forecast']:.1f}× the {money(row['forecast'])} we expected.")
        return f"Price hit {money(row['price'])} on {when}, {money(row['miss'])} above the {money(row['forecast'])} expected."
    return (f"Price fell to {money(row['price'])} on {when}, "
            f"{money(abs(row['miss']))} below the {money(row['forecast'])} expected.")


# ---- charts -----------------------------------------------------------------------------------------
def time_axis(d):
    span = (d["time_uk"].max() - d["time_uk"].min()).days
    fmt = "%a %-I%p" if span <= 4 else "%d %b"
    return alt.X("time_uk:T", title=None, axis=alt.Axis(format=fmt, labelFlush=False))


def line_chart(d, columns, names, colours, dashes, y_title, height=300, zero=True, tooltip_fmt=",.1f", extra=None):
    """Lines with a legend and a dash pattern per series, so identity never relies on colour alone."""
    long = d[["time_uk"] + columns].melt("time_uk", var_name="col", value_name="value")
    long["Series"] = long["col"].map(dict(zip(columns, names)))
    base = alt.Chart(long).encode(
        x=time_axis(d), y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=zero)),
        color=alt.Color("Series:N", scale=alt.Scale(domain=names, range=colours),
                        legend=alt.Legend(orient="top", title=None, symbolType="stroke", symbolStrokeWidth=3, labelLimit=400,
                                          labelColor=ink(), labelFontSize=13)),
        strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=names, range=dashes), legend=None),
        tooltip=[alt.Tooltip("time_uk:T", title="UK time", format="%a %d %b %Y %H:%M"), "Series:N",
                 alt.Tooltip("value:Q", title=y_title, format=tooltip_fmt)])
    layers = [base.mark_line(strokeWidth=2)]
    if extra:
        layers = extra[0] + layers + extra[1]
    return alt.layer(*layers).properties(height=height)


def price_chart(d, peaks=None, shade=None):
    """Actual vs forecast price. Red dots = unusual hours; labelled dots = the biggest events in view."""
    top = float(d[["price", "forecast"]].max().max()) * 1.18
    under, over = [], []
    if shade is not None:
        under.append(alt.Chart(pd.DataFrame({"s": [shade[0]], "e": [shade[1]]}))
                     .mark_rect(color=FLAG, opacity=0.12).encode(x="s:T", x2="e:T"))
    flagged = d[d["flag"]]
    if not flagged.empty:
        over.append(alt.Chart(flagged).mark_point(shape="circle", filled=True, size=70, color=FLAG, stroke=ink(),
                                                  strokeWidth=0.8, opacity=1)
                    .encode(x="time_uk:T", y="price:Q",
                            tooltip=[alt.Tooltip("time_uk:T", title="UK time", format="%a %d %b %Y %H:%M"),
                                     alt.Tooltip("price:Q", title="Actual £/MWh", format=".1f"),
                                     alt.Tooltip("forecast:Q", title="Forecast £/MWh", format=".1f"),
                                     alt.Tooltip("miss:Q", title="Surprise £/MWh", format="+.1f")]))
    if peaks is not None and len(peaks):
        lab = pd.DataFrame({"time_uk": [p["time_uk"] for p in peaks], "price": [p["price"] for p in peaks],
                            "label": [f"{hour_label(p['time_uk'])}: {money(p['price'])}" for p in peaks]})
        over.append(alt.Chart(lab).mark_text(dy=-14, fontSize=12, fontWeight="bold", color=ink())
                    .encode(x="time_uk:T", y="price:Q", text="label:N"))
    chart = line_chart(d, ["price", "forecast"], ["Actual price", "Forecast (made the day before)"],
                       [ACTUAL, FORECAST], [[1, 0], [6, 4]], "Price (£ per megawatt-hour)", height=340,
                       extra=(under, over))
    return chart.resolve_scale(y="shared").properties(height=340)


def wind_chart(d):
    pct = d.assign(pct=d["wind_vs_30d"] * 100)
    line = alt.Chart(pct).mark_line(color=WIND, strokeWidth=2).encode(
        x=time_axis(d), y=alt.Y("pct:Q", title="Wind power (% of normal)"),
        tooltip=[alt.Tooltip("time_uk:T", title="UK time", format="%a %d %b %H:%M"),
                 alt.Tooltip("pct:Q", title="% of normal", format=".0f"),
                 alt.Tooltip("wind:Q", title="Wind output MW", format=",.0f")])
    rule = alt.Chart(pd.DataFrame({"y": [100]})).mark_rule(color=ink(), strokeDash=[4, 4], opacity=0.6).encode(y="y:Q")
    label = alt.Chart(pd.DataFrame({"y": [100], "t": ["normal"]})).mark_text(
        align="left", dx=4, dy=-6, color=ink(), fontSize=11).encode(y="y:Q", text="t:N", x=alt.value(2))
    return (line + rule + label).properties(height=230)


def demand_chart(d):
    return line_chart(d, ["load_actual", "load_forecast"], ["Actual demand", DEMAND_EXPECT],
                      [DEMAND, DEMAND_EXP], [[1, 0], [5, 4]], "Demand (megawatts)", height=230, zero=False,
                      tooltip_fmt=",.0f")


def day_shape_chart(d):
    by_hour = d.groupby(d["time_uk"].dt.hour)[["price", "forecast"]].mean().reset_index().rename(columns={"time_uk": "hour"})
    long = by_hour.melt("hour", var_name="col", value_name="value")
    names = ["Actual price", "Forecast"]
    long["Series"] = long["col"].map({"price": names[0], "forecast": names[1]})
    expr = ("datum.value == 0 ? '12am' : datum.value < 12 ? datum.value + 'am' : "
            "datum.value == 12 ? '12pm' : (datum.value - 12) + 'pm'")
    return alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("hour:Q", title="Hour of the day (UK time)", axis=alt.Axis(values=[0, 3, 6, 9, 12, 15, 18, 21], labelExpr=expr)),
        y=alt.Y("value:Q", title="Average price (£/MWh)", scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=alt.Scale(domain=names, range=[ACTUAL, FORECAST]),
                        legend=alt.Legend(orient="top", title=None, labelColor=ink(), labelFontSize=13)),
        strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=names, range=[[1, 0], [6, 4]]), legend=None),
        tooltip=[alt.Tooltip("hour:Q", title="Hour"), "Series:N", alt.Tooltip("value:Q", format=".1f", title="£/MWh")],
    ).properties(height=260)


def weekday_chart(d):
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    g = d.groupby("weekday")["price"].mean().reindex(order).dropna().reset_index()
    base = alt.Chart(g).encode(x=alt.X("weekday:N", sort=order, title=None, axis=alt.Axis(labelColor=ink(), labelAngle=0)),
                               y=alt.Y("price:Q", title="Average price (£/MWh)"))
    bars = base.mark_bar(color=ACTUAL, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        tooltip=["weekday:N", alt.Tooltip("price:Q", title="£/MWh", format=".1f")])
    text = base.mark_text(dy=-8, color=ink(), fontWeight="bold").encode(text=alt.Text("price:Q", format=".0f"))
    return (bars + text).properties(height=260)


# ---- briefing panel ---------------------------------------------------------------------------------
def show_trace(record):
    """A saved run of the agent: what it was asked, which tools it called, in what order, and what came back."""
    with st.expander("How the agent got here (saved run)"):
        st.markdown(f"**Question it was given:** {record.get('question', 'n/a')}")
        trace = record.get("trace")
        if trace:
            for i, step in enumerate(trace, 1):
                args = ", ".join(f"{k}={v!r}" for k, v in (step.get("args") or {}).items())
                st.markdown(f"**Step {i}.** `{step['tool']}({args})`")
                st.caption("Returned: " + str(step.get("result", "")))
        else:
            order = record.get("tools_called", [])
            st.markdown("**Tools it called, in order:** " + (" → ".join(f"`{t}`" for t in order) if order else "none recorded"))
            st.caption("This older record saved only the tool names. Regenerating it saves the full steps.")
        st.markdown("**Guardrails on every run**")
        st.markdown(
            "- Five read-only tools. It cannot run code, write files or call outside services.\n"
            "- At most 8 steps, then it must stop.\n"
            "- Every number must come from a tool result, and the answer is then checked automatically (see above).\n"
            "- A flag is described as \"consistent with\", never as a cause. If no document supports a reason, it says so.\n"
            "- Briefings are written offline and saved, so visitors cannot trigger model calls or costs.")


def show_briefing(record):
    if record.get("model") == "stub":
        st.warning("This briefing was made by the scripted stand-in model (a template), not a language model.")
    st.markdown(record["briefing"])
    check = record.get("verification", {})
    bad_numbers, bad_quotes = check.get("numbers_unmatched", []), check.get("quotes_unmatched", [])
    summary = (f"Automatic fact-check: {check.get('numbers_checked', 0)} numbers and {check.get('quotes_checked', 0)} "
               f"quotations compared with the data and documents the AI was given; "
               f"{len(bad_numbers) + len(bad_quotes)} not found.")
    (st.success if not (bad_numbers or bad_quotes) else st.warning)(summary)
    if bad_numbers:
        st.write("Numbers to double-check:", ", ".join(bad_numbers))
    for quote in bad_quotes:
        st.write(f'Quotation not found in the documents: "{quote}"')
    show_trace(record)
    docs = record.get("documents", [])
    if docs:
        st.caption("Documents the AI read: " + " · ".join(f"[{d['title']}]({d['source']})" if d.get("source") else d["title"]
                                                           for d in docs))
    else:
        st.caption("The AI found no relevant document for this event.")
    st.caption(f"Written by {record.get('model')} on {str(record.get('generated_at', ''))[:10]}. The fact-check cannot "
               "catch a wrong explanation. A flag says the price was unusual versus the forecast, not why.")



# ---- the live "tomorrow" tab ----------------------------------------------------------------------------
def band_chart(d, actual=None, height=300):
    """Shaded 80% range, median line, and (optionally) what the price really did."""
    d = d.copy()
    band = alt.Chart(d).mark_area(color=FORECAST, opacity=0.22).encode(
        x=time_axis(d), y=alt.Y("p10:Q", title="Price (£ per megawatt-hour)", scale=alt.Scale(zero=False)), y2="p90:Q")
    med = alt.Chart(d).mark_line(color=FORECAST, strokeWidth=2.5).encode(
        x=time_axis(d), y="p50:Q",
        tooltip=[alt.Tooltip("time_uk:T", title="UK time", format="%a %d %b %H:%M"),
                 alt.Tooltip("p10:Q", title="Low end £/MWh", format=".0f"), alt.Tooltip("p50:Q", title="Expected £/MWh", format=".0f"),
                 alt.Tooltip("p90:Q", title="High end £/MWh", format=".0f")])
    layers = [band, med]
    if actual is not None:
        layers.append(alt.Chart(actual).mark_line(color=ACTUAL, strokeWidth=1.8).encode(
            x=time_axis(actual), y="y:Q", tooltip=[alt.Tooltip("time_uk:T", format="%a %d %b %H:%M"),
                                                    alt.Tooltip("y:Q", title="Real price £/MWh", format=".0f")]))
    return alt.layer(*layers).properties(height=height)


def vs_baseline(mae, base):
    gain = (1 - mae / base) * 100
    return f"{abs(gain):.0f}% {'better' if gain >= 0 else 'worse'} than 'same as 2 days ago'"


def render_provenance(meta):
    """Where the numbers come from and how fresh they are, shown before anything else on the live view."""
    if not meta or not meta.get("last_run"):
        st.caption("**Source:** Elexon Market Index Price (BMRS), hourly. The daily job has not run yet.")
        return
    run = pd.Timestamp(meta["last_run"])
    run = run.tz_localize("UTC") if run.tzinfo is None else run.tz_convert("UTC")
    run_uk = run.tz_convert(TZ)
    through = pd.Timestamp(meta["data_through"]) if meta.get("data_through") else None
    through = (through.tz_localize("UTC") if through is not None and through.tzinfo is None else through)
    age = pd.Timestamp.now(tz="UTC") - run
    age_txt = f"{int(age.total_seconds() // 3600)} h ago" if age < pd.Timedelta(days=2) else f"{age.days} days ago"
    stale = age > pd.Timedelta(hours=36)
    with st.container(border=True):
        c = st.columns(3)
        c[0].markdown("**Source**  \nElexon Market Index Price, via the BMRS Insights API")
        c[1].markdown(f"**Last refreshed**  \n{run_uk:%a %d %b %H:%M} UK time  \n({run:%H:%M} UTC) · {age_txt}")
        c[2].markdown("**Real prices up to**  \n" + (f"{through.tz_convert(TZ):%a %d %b %H:%M} UK time" if through is not None else "n/a")
                      + "  \nTimes shown in UK time (GMT/BST)")
        if stale:
            st.warning("The daily job has not refreshed for over 36 hours, so this forecast may be out of date.")
        st.caption("Contains BMRS data © Elexon Limited copyright and database right. A demonstration of method, not trading advice.")


def render_tomorrow(live):
    latest = live.get("forecast_latest")
    if latest is None or latest.empty:
        st.info("The live forecast has not been generated yet. Run `python run_live.py` once, or let the daily job "
                "run (see the README). This tab then shows tomorrow's price with a likely range.")
        return
    meta = live.get("live_meta") or {}
    day = latest["time_uk"].iloc[0].normalize()
    peak = latest.loc[latest["p50"].idxmax()]
    st.markdown(f"### {day:%A %d %B}: expected to average **{money(latest['p50'].mean())} per MWh**, "
                f"peaking around **{hour_label(peak['time_uk']).split(', ')[1]}** at about **{money(peak['p50'])}**.")
    k = st.columns(3)
    k[0].metric("Expected average", f"{money(latest['p50'].mean())}/MWh", help="Average of the hourly median forecasts for the day.")
    k[1].metric("Expected peak", f"{money(peak['p50'])}/MWh", help="The most expensive hour in the median forecast.")
    k[2].metric("Range at the peak", f"{money(peak['p10'])} to {money(peak['p90'])}",
                help="The real price should land inside this range about 8 times out of 10.")
    st.altair_chart(band_chart(latest), width="stretch")
    st.caption("**Line:** best guess per hour. **Band:** likely range, the real price should land inside it about 8 hours in 10. "
               + ("**Method:** " + meta["method_description"] + " " if meta.get("method_description") else "")
               + "Issued " + (str(meta.get("last_run", ""))[:16].replace("T", " ") + " UTC." if meta else "recently."))

    st.subheader("Has this been reliable?")
    live_m, bt_m = live.get("live_metrics"), live.get("backtest_metrics")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("#### Live record")
        if live_m and live_m.get("days_scored"):
            n = live_m["days_scored"]
            st.metric(f"Typical error, {n} day{'s' if n != 1 else ''} scored", f"{money(live_m['mae_model'])}/MWh",
                      delta=vs_baseline(live_m["mae_model"], live_m["mae_same_as_2d_ago"]), delta_color="off")
            st.caption(f"The real price landed inside the range **{live_m['coverage'] * 100:.0f}%** of the time (target 80%). "
                       "Each forecast is saved once, before the day happens, and never edited."
                       + (" **Only a few days so far, so it is too early to judge.**" if n < 14 else ""))
        else:
            st.write("Not enough history yet. Forecasts are saved before each day and scored as real prices arrive.")
    with right, st.container(border=True):
        st.markdown("#### Dress rehearsal")
        if bt_m:
            st.metric(f"Typical error, last {bt_m['days']} days", f"{money(bt_m['mae_model'])}/MWh",
                      delta=vs_baseline(bt_m["mae_model"], bt_m["mae_same_as_2d_ago"]), delta_color="off")
            st.caption(f"Forecasting each past day using only what was known the day before, the real price landed "
                       f"inside the range **{bt_m['coverage_calibrated'] * 100:.0f}%** of the time (target 80%).")
        else:
            st.write("The rehearsal has not been run yet.")
    bt = live.get("backtest")
    if bt is not None and not bt.empty:
        st.markdown("**The last two weeks, forecast vs what really happened**")
        recent = bt[bt["time_uk"] >= bt["time_uk"].max() - pd.Timedelta(days=14)]
        st.altair_chart(band_chart(recent, actual=recent), width="stretch")
        st.caption("Amber: real price. Blue: forecast made the day before. Amber outside the band means the market surprised us.")

# ---- about ------------------------------------------------------------------------------------------
def render_about():
    st.markdown("""
**Three views.** *Live forecast* predicts tomorrow's price with a calibrated likely range. *Past prices* replays every
day since 2022 the same way and studies the surprises. Both use the Elexon Market Index. *Method study* is where the
approach was developed: a trained model, unusual-hour flags and AI briefings on 2019 to September 2020 day-ahead auction
prices. That is a different price series, so its numbers are not comparable.

**How the method works** (shown on the 2019-2020 data). A forecast made at 09:00 UK time on the day before delivery, for each hour of the next day, using
only information available then (prices up to the previous day, and the calendar). A flag means an hour's price was
unusually far from that forecast compared with recent weeks. **A flag is not a cause.** Briefings use "consistent with"
wording because the data cannot prove why a price moved.

**How the AI briefings are made.** A language model (Gemini) can call five tools: forecast, events, hour-by-hour
context, accuracy figures, and a search of public documents. Every number it states must come from a tool result, and
an automatic check compares the numbers and quotations in each briefing with those results. The check does not
verify explanations or units, so treat briefings as a well-sourced starting point, not a verdict.

**Known limits**
- The model has no wind forecast, gas or carbon price, or plant outage data. These drive many price spikes.
- Price levels drift between years (2018 was high, 2020 low), and the model cannot predict beyond what it has seen.
- 2020 was unusual (COVID demand, windy weekends), so its flags are not typical.
- The model has no bank-holiday feature yet.
- The document library is small, so "no documented reason found" is a common and correct answer.
- The method study ends on 30 Sep 2020. On the newer live data a simple rule beat the trained model, so the live views use the rule.
- On the live data, wind and demand are the actual outturn from Elexon, used only to explain events afterwards, never as forecast inputs.
""")
    st.subheader("Glossary")
    st.table(pd.DataFrame([
        ("Megawatt-hour (MWh)", "A unit of electrical energy. Wholesale electricity is priced in pounds per MWh (£/MWh)."),
        ("Day-ahead price", "The price agreed the day before for each hour of delivery."),
        ("Forecast", "Our prediction of that price, made at 9am the day before."),
        ("Miss / surprise", "Real price minus forecast. Positive means the price was higher than we predicted."),
        ("Typical forecast error (MAE)", "The average size of the miss across all hours. Lower is better."),
        ("Unusual hour (flag)", "An hour whose miss is much bigger than normal for recent weeks. It describes size, not cause."),
        ("Event", "A run of consecutive unusual hours, treated as one occurrence."),
        ("Wind (% of normal)", "Wind power compared with its own average over the previous 30 days."),
        ("Bias", "Whether the forecast tends to be too high or too low on average."),
        ("Baseline", "A simple comparison rule: the price at the same hour yesterday."),
        ("Margin (in briefings)", "Spare generating capacity beyond what is needed. Low margins mean a tight system and higher prices."),
    ], columns=["Term", "Plain meaning"]).set_index("Term"))


# ---- ask the documents ------------------------------------------------------------------------------
MAX_QUESTIONS = 8          # per browser session, so a public link cannot run up an API bill


@st.cache_resource(show_spinner="Reading the document library...")
def get_doc_index(has_key):
    from src import rag
    return rag.build_index()


def render_ask():
    import os
    st.subheader("Ask the documents")
    st.markdown("A question-and-answer box over a small library of public reports on what moves GB electricity prices "
                "(Drax results, the system operator's market report, an Ofgem note, mostly 2020). It answers **only from "
                "those documents**, shows which one, and says so when they do not cover the question. It is document "
                "search with a checked summary, not an autonomous agent, and it knows nothing about today's prices.")
    try:
        key = st.secrets.get("GEMINI_API_KEY", None)
    except Exception:
        key = None
    if key:
        os.environ["GEMINI_API_KEY"] = key
    from src import ask as ask_mod
    from src import rag
    docs = list(rag.DOCS_DIR.glob("*.txt")) + list(rag.DOCS_DIR.glob("*.md")) if rag.DOCS_DIR.exists() else []
    if not docs:
        st.info("This hosted version does not include the document library, because the source reports belong to their "
                "publishers. To try it, run the project locally: `python fetch_docs.py`, then `streamlit run dashboard.py`. "
                "The saved briefings in *Method study* show the same idea: which documents the AI read, the link to each, "
                "and the automatic fact-check.")
        return
    index = get_doc_index(bool(os.getenv("GEMINI_API_KEY")))
    st.caption(f"Library: {len(docs)} documents, {len(index['chunks'])} passages. Search: "
               + ("meaning-based (embeddings)." if index["backend"] == "gemini" else "word matching.")
               + (" Answers are written by an AI and fact-checked against the passages." if os.getenv("GEMINI_API_KEY")
                  else " No AI key is set here, so you get the matching passages themselves."))
    st.caption("Try: *Why were prices high when wind was low?*  ·  *What did lockdown do to demand?*  ·  *Who won the football?*")
    history = st.session_state.setdefault("ask_history", [])
    for turn in history:
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            show_answer(turn["r"])
    question = st.chat_input("Ask about what drives GB electricity prices")
    if not question:
        return
    if len(history) >= MAX_QUESTIONS:
        st.warning(f"That is the limit of {MAX_QUESTIONS} questions per visit. Reload the page to start again.")
        return
    generate = ask_mod.gemini_generate if os.getenv("GEMINI_API_KEY") else None
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"), st.spinner("Searching the documents..."):
        result = ask_mod.ask(question, search_fn=lambda q, k: rag.search(q, top_k=k), generate=generate)
        show_answer(result)
    if result["status"] != "bad_question":
        history.append({"q": question, "r": result})


def show_answer(r):
    if r["status"] == "bad_question":
        st.warning(r["note"])
        return
    if r["status"] == "no_evidence":
        st.warning(r["answer"])
        return
    if r["mode"] == "written":
        st.markdown(r["answer"])
        st.caption("Written by an AI from the passages below. Numbers and quotations were checked against them. "
                   "[1] means passage 1.")
    else:
        st.markdown("**Relevant passages** (no written answer)")
        if r.get("note"):
            st.caption(r["note"])
    for i, h in enumerate(r["passages"], 1):
        with st.expander(f"[{i}] {h['title']}  ·  {h['covers']}", expanded=(r["mode"] != "written" and i == 1)):
            st.write(h["text"])
            st.caption((f"[Source]({h['source']})" if h.get("source") else "No link") + f"  ·  relevance {h['score']:.2f}")

_SPIKE_STUDY = ("Electricity can't be stored cheaply at scale, so supply has to match demand every hour. When demand is high and "
    "the cheap sources (wind, solar, nuclear) are producing less than usual, the grid leans on more expensive "
    "plants and the price rises. In this data, the biggest spikes are **consistent with** that pattern: wind was "
    "far below its normal level and demand was high. The Drax *Electric Insights* report for the quarter "
    "describes the same September spike as caused by very low margins (the spare capacity left in the system). "
    "That is context, not proof for any one hour: we don't have data on power-plant outages, gas prices or "
    "bidding behaviour.")
_SPIKE_LIVE = ("Electricity can't be stored cheaply at scale, so supply has to match demand every hour. When demand is high and "
    "cheap sources (wind, solar, nuclear) produce less than usual, the grid leans on more expensive plants and the price "
    "rises. A forecast built only from past prices cannot see that happening, so these spikes mostly surprise it. That is "
    "why they are flagged rather than predicted. This is context, not proof for any one hour: wind, demand, plant outages "
    "and gas prices are not in this dataset yet.")

# ---- header and view switch -------------------------------------------------------------------------
st.title("ECHO: Britain's electricity price, forecast and explained")
view = st.radio("View", ["Live forecast", "Past prices", "Method study", "Ask the documents", "About"], horizontal=True,
                label_visibility="collapsed", key="view")
if view == "Live forecast":
    live = load_live()
    render_provenance(live.get("live_meta"))
    render_tomorrow(live)
    st.stop()
if view == "Ask the documents":
    render_ask()
    st.stop()
if view == "About":
    render_about()
    st.stop()

# the two analysis views run the same four tabs on different data
STUDY = view == "Method study"
OUT_DIR = ROOT / ("echo_outputs" if STUDY else "live_outputs/analysis")
BRIEF_DIR = ROOT / ("briefings" if STUDY else "live_outputs/briefings")
if not (OUT_DIR / "hourly.csv").exists():
    st.info("The analysis of the live data has not been built yet. Run `python run_live.py` (or `python -m src.live.analysis`) once.")
    st.stop()
hourly, events = load_hourly(str(OUT_DIR)), load_events(str(OUT_DIR))
metrics, briefings = load_metrics(str(OUT_DIR)), load_briefings(str(BRIEF_DIR))
data_first, last_day = hourly["time_uk"].min().normalize(), hourly["time_uk"].max().normalize()
SIZE_BARS = tuple(metrics.get("size_bars", SIZE_BARS))
DEMAND_REF = metrics.get("demand_reference", DEMAND_REF)
DEMAND_EXPECT = metrics.get("demand_expect_label", DEMAND_EXPECT)
HAS_DRIVERS = bool(hourly["wind_vs_30d"].notna().any())
BASELINE = metrics.get("baseline_label", "same as yesterday")
FORECAST_NAME = metrics.get("forecast_label", "Our model")

if STUDY:
    st.caption(f"**Data:** day-ahead auction price (Open Power System Data), hourly, {data_first:%b %Y} to {last_day:%b %Y}. "
               "This is where the method was developed: a trained model, unusual-hour flags and AI briefings. The same "
               "idea is then applied to the live data in **Past prices**.")
    PRESETS = {
        "Latest month (September 2020)": (last_day - pd.Timedelta(days=29), last_day),
        "The September 2020 price spikes": (pd.Timestamp("2020-09-10"), pd.Timestamp("2020-09-24")),
        "Lockdown spring 2020": (pd.Timestamp("2020-04-01"), pd.Timestamp("2020-06-30")),
        "All of 2019": (pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-31")),
        "Choose my own dates": None}
    SPIKE_PRESET = "The September 2020 price spikes"
else:
    st.caption(f"**Data:** Elexon Market Index Price, hourly, {data_first:%b %Y} to {last_day:%b %Y}. Every past day was forecast the "
               "way the live job does it, using only prices at least two days old. Hours far from that forecast are flagged "
               "as unusual. Pick a period below.")
    top = events.loc[events["biggest_miss"].abs().idxmax(), "start"].normalize() if len(events) else last_day
    PRESETS = {
        "Last 30 days": (last_day - pd.Timedelta(days=29), last_day),
        "Last 90 days": (last_day - pd.Timedelta(days=89), last_day),
        "Last 12 months": (last_day - pd.Timedelta(days=364), last_day),
        "The biggest surprise": (top - pd.Timedelta(days=3), top + pd.Timedelta(days=3)),
        "Choose my own dates": None}
    SPIKE_PRESET = "The biggest surprise"

with st.container(border=True):
    st.markdown("**Choose a period**")
    preset = st.radio("Period", list(PRESETS), horizontal=True, label_visibility="collapsed")
    if PRESETS[preset] is None:
        picked = st.date_input("Dates (UK)", value=(last_day - pd.Timedelta(days=29), last_day),
                               min_value=data_first.date(), max_value=last_day.date())
    else:
        picked = PRESETS[preset]

if not isinstance(picked, (tuple, list)) or len(picked) != 2:
    st.info("Pick an end date to see the range.")
    st.stop()

lo = max(pd.Timestamp(picked[0]), data_first)
hi = min(pd.Timestamp(picked[1]), last_day) + pd.Timedelta(days=1)
window = hourly[(hourly["time_uk"] >= lo) & (hourly["time_uk"] < hi)]
window_events = events[(events["start"] < hi) & (events["end"] >= lo)]
if window.empty:
    st.warning("There is no data in that range. Try another period.")
    st.stop()
ranked = window_events.reindex(window_events["biggest_miss"].abs().sort_values(ascending=False).index)
peaks = [peak_row(hourly, e) for _, e in ranked.iterrows()]
last_shown = (hi - pd.Timedelta(days=1)).normalize()

tab_story, tab_drivers, tab_events, tab_trust = st.tabs(
    ["Story", "What drives the price", "Unusual events", "Can we trust it?"])

# ---- tab 1: the story -------------------------------------------------------------------------------
with tab_story:
    mae, avg = window["miss"].abs().mean(), window["price"].mean()
    n_flag, n_ev = int(window["flag"].sum()), len(window_events)
    story = (f"From **{lo:%d %b %Y}** to **{last_shown:%d %b %Y}**, electricity in Great Britain cost "
             f"**{money(avg)} per megawatt-hour** on average. "
             + ("Our forecast was usually close: in a typical hour it was " if mae / avg < 0.2 else "In a typical hour our forecast was ")
             + f"off by about **{money(mae)}**.")
    if n_ev:
        top = peaks[0]
        story += (f" But **{n_flag} hours** were far from the forecast, grouped into **{n_ev} unusual "
                  f"event{'s' if n_ev != 1 else ''}**. The biggest surprise: {headline(top)}")
    else:
        story += " No hour in this period was unusually far from the forecast."
    st.markdown(f"### {story}")

    k = st.columns(4)
    k[0].metric("Average price", f"{money(avg)}/MWh", help="The average wholesale price over the period, in pounds per megawatt-hour.")
    k[1].metric("Typical forecast error", f"{money(mae)}/MWh",
                help="On an average hour, how far the forecast was from the real price (mean absolute error). Lower is better.")
    k[2].metric("Unusual hours", f"{n_flag}", help="Hours where the price was far from the forecast, compared with recent weeks.")
    if n_ev:
        k[3].metric("Biggest surprise", f"{money(peaks[0]['miss'], signed=True)}/MWh",
                    help="The largest gap between the real price and the forecast in the period. Plus means the price was higher than predicted.")
    else:
        k[3].metric("Biggest surprise", "None")

    st.subheader("Price: what happened vs what we predicted")
    st.altair_chart(price_chart(window, peaks[:3]), width="stretch")
    st.caption("**How to read this:** the amber line is the real price. The blue dashed line is what we predicted the "
               "morning before. Where they sit together, the forecast was good. **Red dots are unusual hours**, "
               "and the labels name the biggest ones. You can zoom with the scroll wheel and drag to pan.")

    with st.expander("Why do prices spike? (plain-English background)"):
        st.markdown(_SPIKE_STUDY if STUDY else _SPIKE_LIVE)

# ---- tab 2: drivers ---------------------------------------------------------------------------------
with tab_drivers:
    if HAS_DRIVERS:
        st.markdown("Prices depend heavily on **how much wind is blowing** and **how much electricity people are using**. "
                    "Here are both for the same period.")
        left, right = st.columns(2)
        with left:
            st.subheader("Wind power")
            st.altair_chart(wind_chart(window), width="stretch")
            st.caption("100% is a normal level of wind compared with the previous 30 days. **Below 100% means calmer than "
                       "usual**, which tends to push prices up.")
        with right:
            st.subheader("Demand")
            st.altair_chart(demand_chart(window), width="stretch")
            st.caption("Violet is real demand. Grey dashed is " + ("what the grid operator expected the day before" if STUDY else
                       "its usual level for each hour (the average of the same hour on the same kind of day over the previous four weeks)")
                       + ". Demand rises on cold, dark evenings.")
        dv = metrics.get("drivers")
        if dv and not STUDY:
            lo, al = dv["low_wind_share_in_high_flagged"] * 100, dv["low_wind_share_all"] * 100
            verdict = ("That is consistent with low wind pushing prices above the forecast." if lo > 1.3 * al else
                       "So low wind alone does not explain these surprises.")
            st.info(f"**What the data says:** of the {dv['high_flagged_hours']:,} unusually expensive hours since "
                    f"{metrics['first_day'][:4]}, **{lo:.0f}%** had wind below 70% of normal, compared with **{al:.0f}%** of all hours. {verdict}")
    else:
        st.markdown("Wind and demand are the biggest drivers of price, but they are **not connected to this dataset yet**. "
                    "Until they are, here are the patterns that need no extra data: **time of day** and **day of the week**.")
    left, right = st.columns(2) if not HAS_DRIVERS else (st.container(), st.container())
    with left:
        st.subheader("A typical day")
        st.altair_chart(day_shape_chart(window), width="stretch")
        st.caption("Average price at each hour of the day over the period. Most days have a morning bump and an evening "
                   "peak when people cook and switch on lights and heating. Our forecast follows this daily shape well.")
    if not HAS_DRIVERS:
        with right:
            st.subheader("A typical week")
            st.altair_chart(weekday_chart(window), width="stretch")
            st.caption("Average price by day of the week over the period. Weekends are usually cheaper because businesses use less power.")

# ---- tab 3: events ----------------------------------------------------------------------------------
with tab_events:
    if window_events.empty:
        st.info(f"No unusual events in this period. Try *{SPIKE_PRESET}* or a longer period above.")
    else:
        st.markdown("An **event** is one or more consecutive hours where the price was far from the forecast. "
                    "They are ranked by size, biggest first.")
        cards = st.columns(min(3, len(ranked)))
        for col, (_, ev), pk in zip(cards, ranked.head(3).iterrows(), peaks):
            with col.container(border=True):
                size = size_of_surprise(pk["miss"])
                st.markdown(f":{SIZE_COLOUR[size]}[**{size} surprise**]")
                st.markdown(f"#### {hour_label(pk['time_uk'])}")
                st.write(headline(pk))
                st.caption(wind_phrase(pk["wind_vs_30d"]) + "  \n" + demand_phrase(pk["load_actual"], pk["load_forecast"])
                           if HAS_DRIVERS else day_note(pk))
                st.caption("✔ AI briefing ready" if f"{ev['start']:%Y-%m-%d %H:%M}" in briefings else "No AI briefing yet")
        st.caption(f"Size of surprise is a simple scale of our own: **notable** under £{SIZE_BARS[0]:.0f}, **major** £{SIZE_BARS[0]:.0f} or more, "
                   f"**extreme** £{SIZE_BARS[1]:.0f} or more away from the forecast, per megawatt-hour.")

        st.subheader("Look closer at one event")
        labels = [f"{hour_label(p['time_uk'])}  |  {size_of_surprise(p['miss'])}  |  price {money(p['price'])} vs {money(p['forecast'])} expected"
                  for p in peaks]
        choice = st.selectbox("Choose an event", labels, label_visibility="collapsed")
        idx = labels.index(choice)
        event, pk = ranked.iloc[idx], peaks[idx]
        around = hourly[(hourly["time_uk"] >= event["start"] - pd.Timedelta(hours=24)) &
                        (hourly["time_uk"] <= event["end"] + pd.Timedelta(hours=24))]
        with st.container(border=True):
            st.markdown(f"#### {headline(pk)}")
            st.altair_chart(price_chart(around, [pk], shade=(event["start"], event["end"] + pd.Timedelta(hours=1))),
                            width="stretch")
            st.caption("The shaded band is the unusual period. The chart shows the day before and the day after for context.")
            f = st.columns(3)
            f[0].metric("Price vs forecast", f"{money(pk['price'])} vs {money(pk['forecast'])}",
                        help="Actual price and the forecast at the most surprising hour of the event.")
            if HAS_DRIVERS:
                f[1].metric("Wind power", f"{pk['wind_vs_30d'] * 100:.0f}% of normal",
                            help="Wind output compared with its own average over the previous 30 days.")
                f[2].metric("Demand", demand_phrase(pk["load_actual"], pk["load_forecast"]).replace("Demand was ", "").capitalize())
            else:
                f[1].metric("Typical miss then", f"{money(pk['typical'])}/MWh",
                            help="The average size of the forecast's miss over the previous four weeks. This event was at least "
                                 f"{metrics.get('flag_bar_k', 0):g} times that.")
                f[2].metric("Day", pk["weekday"] + (" (bank holiday)" if pk["bank_holiday"] else ""))
            if event["bank_holiday"]:
                st.caption(f"This was a bank holiday: {event['bank_holiday']}.")

        st.subheader("What the AI assistant found")
        record = briefings.get(f"{event['start']:%Y-%m-%d %H:%M}")
        if record:
            show_briefing(record)
        else:
            if STUDY:
                st.info("No AI briefing has been written for this event yet. Create one with:  "
                        f'`python generate_briefings.py --event "{event["start"]:%Y-%m-%d %H:%M}"`')
            else:
                st.info("AI briefings for the live data are not written yet. They need documents from 2022 onwards for the "
                        "assistant to search, which is the next step. The 2020 briefings are in the *Method study* view.")

        with st.expander("See all events in this period as a table"):
            st.dataframe(pd.DataFrame({
                "When (UK)": ranked["start"].dt.strftime("%a %d %b %Y %H:%M"),
                "Unusual hours": ranked["flagged_hours"],
                "Biggest miss (£/MWh)": ranked["biggest_miss"],
                "Direction": ranked["direction"],
                **({"Wind (% of normal)": (ranked["avg_wind_vs_30d"] * 100).round(0)} if HAS_DRIVERS else {}),
                "AI briefing": ["yes" if f"{s:%Y-%m-%d %H:%M}" in briefings else "-" for s in ranked["start"]],
            }), width="stretch", hide_index=True)

# ---- tab 4: trust -----------------------------------------------------------------------------------
with tab_trust:
    years = sorted(k for k in metrics if k.isdigit())
    if STUDY:
        st.markdown("We tested the forecast on **2019 and Jan–Sep 2020**, data it never saw while learning. "
                    "To judge it fairly we compare it with a simple rule: *predict that the price will be the same as yesterday at "
                    "this hour*.")
    else:
        st.markdown(f"We replayed **{metrics['first_day']} to {metrics['last_day']}** one day at a time, forecasting each day using "
                    "only information from at least two days earlier, then compared with what happened. To judge it fairly we "
                    "compare it with a simple rule: *predict the same price as 2 days ago at this hour*.")
    cols = st.columns(len(years))
    for col, y in zip(cols, years):
        m = metrics[y]
        gain = (1 - m["model_mae"] / m["yesterday_mae"]) * 100
        note = m.get("note") or (" (to September)" if STUDY and y == "2020" else "")
        with col.container(border=True):
            st.markdown(f"#### {y}" + (f" ({note})" if note and not note.startswith(" (") else note))
            st.metric("Our forecast is off by", f"{money(m['model_mae'])}/MWh",
                      delta=f"{gain:.0f}% closer than '{BASELINE}'", help="Average gap between forecast and real price, per hour.")
            st.caption(f"'{BASELINE.capitalize()}' would be off by {money(m['yesterday_mae'])}/MWh. "
                       f"On average, real prices came in {money(abs(m['bias']))} {'below' if m['bias'] < 0 else 'above'} the forecast. "
                       f"{m['flag_rate'] * 100:.1f}% of hours were flagged as unusual."
                       + (f" The real price landed inside the likely range {m['coverage'] * 100:.0f}% of the time (target 80%)." if "coverage" in m else ""))
    long = pd.DataFrame([{"Year": y, "Forecast": n, "Error": metrics[y][k]}
                         for y in years for n, k in [(BASELINE.capitalize(), "yesterday_mae"), (FORECAST_NAME, "model_mae")]])
    order = [BASELINE.capitalize(), FORECAST_NAME]
    base = alt.Chart(long).encode(
        x=alt.X("Forecast:N", title=None, sort=order, axis=alt.Axis(labelColor=ink(), labelAngle=0)),
        y=alt.Y("Error:Q", title="Average error (£/MWh), lower is better"))
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        color=alt.Color("Forecast:N", scale=alt.Scale(domain=order, range=["#94a3b8", FORECAST]), legend=None),
        tooltip=["Year:N", "Forecast:N", alt.Tooltip("Error:Q", format=".2f")])
    text = base.mark_text(dy=-8, color=ink(), fontWeight="bold").encode(text=alt.Text("Error:Q", format=".2f"))
    st.altair_chart(alt.layer(bars, text).properties(width=170, height=220).facet(
        column=alt.Column("Year:N", title=None, header=alt.Header(labelColor=ink(), labelFontSize=14))), width="content")
    if STUDY:
        st.info("**Honest read:** the model is roughly 17 to 18% more accurate than the simple rule. That is a real "
                "improvement, but not magic. Sudden spikes caused by tight supply are mostly not predictable from past "
                "prices alone, which is why ECHO flags them and explains them afterwards.")
    else:
        st.info(f"**Honest read:** across all these years the forecast is about {metrics.get('overall_gain_pct', 0):.0f}% closer than the simple "
                "rule. That is a modest gain from a simple method, and it is the result worth trusting: in testing, a trained model did "
                "worse than this rule on recent prices. Spikes from tight supply are mostly not predictable from past prices "
                "alone, which is why ECHO flags them rather than predicting them.")
    with st.expander("Technical details"):
        st.markdown(f"**Model:** {metrics.get('model', 'gradient boosting')}. **Inputs:** {', '.join(metrics.get('features', []))}.  \n"
                    "**Flag rule:** " + metrics.get("flag_rule",
                        f"an hour is flagged when its miss is more than {metrics.get('flag_bar_k', 'n/a')} standard deviations "
                        "beyond normal (a z-score bar set on 2019 so about 1% of hours are flagged).") + "  \n"
                    "**Bias** is the average of actual minus forecast.")

