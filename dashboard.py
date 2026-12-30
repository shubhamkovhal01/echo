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
OUT_DIR = ROOT / "echo_outputs"
BRIEF_DIR = ROOT / "briefings"
TZ = "Europe/London"

# colours chosen to stay readable on both light and dark themes
ACTUAL, FORECAST, FLAG = "#f59e0b", "#4f9cf9", "#ef4444"
WIND, DEMAND, DEMAND_EXP = "#10b981", "#a78bfa", "#94a3b8"

alt.data_transformers.disable_max_rows()
st.set_page_config(page_title="ECHO: GB electricity price intelligence", layout="wide")


# ---- data -------------------------------------------------------------------------------------------
@st.cache_data
def load_hourly():
    df = pd.read_csv(OUT_DIR / "hourly.csv")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["time_uk"] = df["time"].dt.tz_convert(TZ).dt.tz_localize(None)       # UK wall-clock time for display
    df["flag"] = df["flag"].astype(bool)
    df["bank_holiday"] = df["bank_holiday"].fillna("")
    return df


@st.cache_data
def load_events():
    ev = pd.read_csv(OUT_DIR / "events.csv")
    for col in ("start", "end"):
        ev[col] = pd.to_datetime(ev[col], utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
    ev["bank_holiday"] = ev["bank_holiday"].fillna("")
    return ev


@st.cache_data
def load_metrics():
    return json.loads((OUT_DIR / "metrics.json").read_text())


@st.cache_data(ttl=60)
def load_briefings():
    records = {}
    for path in sorted(BRIEF_DIR.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        records[record["start_uk"]] = record
    return records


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
    m = abs(miss)
    return "Extreme" if m >= 100 else "Major" if m >= 50 else "Notable"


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
        return "Demand was close to what the grid operator expected"
    return f"Demand was {abs(pct):.0f}% {'above' if pct > 0 else 'below'} what the grid operator expected"


def peak_row(hourly, event):
    rows = hourly[(hourly["time_uk"] >= event["start"]) & (hourly["time_uk"] <= event["end"])]
    return rows.loc[rows["miss"].abs().idxmax()]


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
    return line_chart(d, ["load_actual", "load_forecast"], ["Actual demand", "Grid operator's expectation"],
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


# ---- briefing panel ---------------------------------------------------------------------------------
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
    docs = record.get("documents", [])
    if docs:
        st.caption("Documents the AI read: " + " · ".join(f"[{d['title']}]({d['source']})" if d.get("source") else d["title"]
                                                           for d in docs))
    else:
        st.caption("The AI found no relevant document for this event.")
    st.caption(f"Written by {record.get('model')} on {str(record.get('generated_at', ''))[:10]}. The fact-check cannot "
               "catch a wrong explanation. A flag says the price was unusual versus the forecast, not why.")


# ---- load -------------------------------------------------------------------------------------------
hourly, events, metrics, briefings = load_hourly(), load_events(), load_metrics(), load_briefings()
data_first, last_day = hourly["time_uk"].min().normalize(), hourly["time_uk"].max().normalize()

PRESETS = {
    "Latest month (September 2020)": (last_day - pd.Timedelta(days=29), last_day),
    "The September 2020 price spikes": (pd.Timestamp("2020-09-10"), pd.Timestamp("2020-09-24")),
    "Lockdown spring 2020": (pd.Timestamp("2020-04-01"), pd.Timestamp("2020-06-30")),
    "All of 2019": (pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-31")),
    "Choose my own dates": None,
}

with st.sidebar:
    st.header("What do you want to look at?")
    preset = st.radio("Period", list(PRESETS), label_visibility="collapsed")
    if PRESETS[preset] is None:
        picked = st.date_input("Dates (UK)", value=(last_day - pd.Timedelta(days=29), last_day),
                               min_value=data_first.date(), max_value=last_day.date())
    else:
        picked = PRESETS[preset]
    with st.expander("Quick glossary", expanded=False):
        st.markdown(
            "**£/MWh**: pounds per megawatt-hour, the wholesale price of electricity.  \n"
            "**Forecast**: our prediction, made at 9am the day before.  \n"
            "**Unusual hour**: the price was far from the forecast compared with recent weeks.  \n"
            "**Wind (% of normal)**: wind power compared with its own last 30 days.  \n"
            "Full list in the *About* tab.")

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

# ---- header -----------------------------------------------------------------------------------------
st.title("ECHO: can we predict Britain's electricity price?")
st.markdown("Every hour, the price of electricity for the next day is set in a wholesale market. ECHO **predicts that "
            "price the morning before**, **flags hours where it was badly wrong**, and an AI assistant explains what "
            "the evidence does and doesn't tell us. Pick a period on the left.")

tab_story, tab_drivers, tab_events, tab_trust, tab_about = st.tabs(
    ["1 · The story", "2 · What drives the price", "3 · Unusual events", "4 · Can we trust the forecast?", "About and glossary"])

# ---- tab 1: the story -------------------------------------------------------------------------------
with tab_story:
    mae, avg = window["miss"].abs().mean(), window["price"].mean()
    n_flag, n_ev = int(window["flag"].sum()), len(window_events)
    story = (f"From **{lo:%d %b %Y}** to **{last_shown:%d %b %Y}**, electricity in Great Britain cost "
             f"**{money(avg)} per megawatt-hour** on average. Our forecast was usually close: in a typical hour it was "
             f"off by about **{money(mae)}**.")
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
        st.markdown(
            "Electricity can't be stored cheaply at scale, so supply has to match demand every hour. When demand is high and "
            "the cheap sources (wind, solar, nuclear) are producing less than usual, the grid leans on more expensive "
            "plants and the price rises. In this data, the biggest spikes are **consistent with** that pattern: wind was "
            "far below its normal level and demand was high. The Drax *Electric Insights* report for the quarter "
            "describes the same September spike as caused by very low margins (the spare capacity left in the system). "
            "That is context, not proof for any one hour: we don't have data on power-plant outages, gas prices or "
            "bidding behaviour.")

# ---- tab 2: drivers ---------------------------------------------------------------------------------
with tab_drivers:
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
        st.caption("Violet is real demand and grey dashed is what the grid operator expected the day before. Demand "
                   "rises on cold, dark evenings.")
    st.subheader("A typical day")
    st.altair_chart(day_shape_chart(window), width="stretch")
    st.caption("Average price at each hour of the day over the period. Most days have a morning bump and an evening "
               "peak when people cook and switch on lights and heating. Our forecast follows this daily shape well.")

# ---- tab 3: events ----------------------------------------------------------------------------------
with tab_events:
    if window_events.empty:
        st.info("No unusual events in this period. Try *The September 2020 price spikes* in the sidebar.")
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
                st.caption(wind_phrase(pk["wind_vs_30d"]) + "  \n" + demand_phrase(pk["load_actual"], pk["load_forecast"]))
                st.caption("✔ AI briefing ready" if f"{ev['start']:%Y-%m-%d %H:%M}" in briefings else "No AI briefing yet")
        st.caption("Size of surprise is a simple scale of our own: **notable** under £50, **major** £50 or more, "
                   "**extreme** £100 or more away from the forecast, per megawatt-hour.")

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
            f[1].metric("Wind power", f"{pk['wind_vs_30d'] * 100:.0f}% of normal",
                        help="Wind output compared with its own average over the previous 30 days.")
            f[2].metric("Demand", demand_phrase(pk["load_actual"], pk["load_forecast"]).replace("Demand was ", "").capitalize())
            if event["bank_holiday"]:
                st.caption(f"This was a bank holiday: {event['bank_holiday']}.")

        st.subheader("What the AI assistant found")
        record = briefings.get(f"{event['start']:%Y-%m-%d %H:%M}")
        if record:
            show_briefing(record)
        else:
            st.info("No AI briefing has been written for this event yet. Create one with:  "
                    f'`python generate_briefings.py --event "{event["start"]:%Y-%m-%d %H:%M}"`')

        with st.expander("See all events in this period as a table"):
            st.dataframe(pd.DataFrame({
                "When (UK)": ranked["start"].dt.strftime("%a %d %b %Y %H:%M"),
                "Unusual hours": ranked["flagged_hours"],
                "Biggest miss (£/MWh)": ranked["biggest_miss"],
                "Direction": ranked["direction"],
                "Wind (% of normal)": (ranked["avg_wind_vs_30d"] * 100).round(0),
                "AI briefing": ["yes" if f"{s:%Y-%m-%d %H:%M}" in briefings else "-" for s in ranked["start"]],
            }), width="stretch", hide_index=True)

# ---- tab 4: trust -----------------------------------------------------------------------------------
with tab_trust:
    years = sorted(k for k in metrics if k.isdigit())
    st.markdown("We tested the forecast on **2019 and Jan–Sep 2020**, data it never saw while learning. "
                "To judge it fairly we compare it with a simple rule: *predict that the price will be the same as yesterday at "
                "this hour*.")
    cols = st.columns(len(years))
    for col, y in zip(cols, years):
        m = metrics[y]
        gain = (1 - m["model_mae"] / m["yesterday_mae"]) * 100
        with col.container(border=True):
            st.markdown(f"#### {y}" + (" (to September)" if y == "2020" else ""))
            st.metric("Our forecast is off by", f"{money(m['model_mae'])}/MWh",
                      delta=f"{gain:.0f}% closer than 'same as yesterday'", help="Average gap between forecast and real price, per hour.")
            st.caption(f"'Same as yesterday' would be off by {money(m['yesterday_mae'])}/MWh. "
                       f"On average, real prices came in {money(abs(m['bias']))} {'below' if m['bias'] < 0 else 'above'} the forecast. "
                       f"{m['flag_rate'] * 100:.1f}% of hours were flagged as unusual.")
    long = pd.DataFrame([{"Year": y, "Forecast": n, "Error": metrics[y][k]}
                         for y in years for n, k in [("Same as yesterday", "yesterday_mae"), ("Our model", "model_mae")]])
    order = ["Same as yesterday", "Our model"]
    base = alt.Chart(long).encode(
        x=alt.X("Forecast:N", title=None, sort=order, axis=alt.Axis(labelColor=ink(), labelAngle=0)),
        y=alt.Y("Error:Q", title="Average error (£/MWh), lower is better"))
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        color=alt.Color("Forecast:N", scale=alt.Scale(domain=order, range=["#94a3b8", FORECAST]), legend=None),
        tooltip=["Year:N", "Forecast:N", alt.Tooltip("Error:Q", format=".2f")])
    text = base.mark_text(dy=-8, color=ink(), fontWeight="bold").encode(text=alt.Text("Error:Q", format=".2f"))
    st.altair_chart(alt.layer(bars, text).properties(width=170, height=220).facet(
        column=alt.Column("Year:N", title=None, header=alt.Header(labelColor=ink(), labelFontSize=14))), width="content")
    st.info("**Honest read:** the model is roughly 17 to 18% more accurate than the simple rule. That is a real "
            "improvement, but not magic. Sudden spikes caused by tight supply are mostly not predictable from past "
            "prices alone, which is why ECHO flags them and explains them afterwards.")
    with st.expander("Technical details"):
        st.markdown(f"**Model:** {metrics.get('model', 'gradient boosting')}. **Inputs:** {', '.join(metrics.get('features', []))}.  \n"
                    f"**Flag rule:** an hour is flagged when its miss is more than {metrics.get('flag_bar_k', 'n/a')} "
                    "standard deviations beyond normal (a z-score bar set on 2019 so about 1% of hours are flagged).  \n"
                    "**Bias** is the average of actual minus forecast.")

# ---- about ------------------------------------------------------------------------------------------
with tab_about:
    st.markdown("""
**What this is.** A forecast made at 09:00 UK time on the day before delivery, for each hour of the next day, using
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
- Data ends on 30 Sep 2020: this is a retrospective tool, not a live forecast.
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