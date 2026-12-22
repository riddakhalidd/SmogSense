"""STEP 4: the dashboard. Start it with:  python -m streamlit run app.py"""
import base64
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from aqi import CATEGORIES, category
from fetch_data import pakistan_today
from prepare_data import FACTORS, load_data, make_features

PAGE, CARD = "#121b20", "#1d2a30"            # dark backgrounds
INK, GREY = "#eef3f3", "#9fb0b5"             # light text
ORANGE, TEAL, PINK = "#ff9d5c", "#4fb3bf", "#ff6f91"
# Small line drawings for the four boxes
ICONS = {
    "Wind": "M3 9h11a3 3 0 1 0-3-3M3 14h15a3 3 0 1 1-3 3M3 19h7",
    "Fire hotspots": "M12 3c1 4 5 5.5 5 10.5a5 5 0 0 1-10 0c0-2 1-3 2-4 .3 1.5 1 2 1.5 2.200C11 9 11 6 12 3z",
    "Humidity": "M12 3c3.5 4.5 6 7.3 6 11a6 6 0 0 1-12 0c0-3.7 2.5-6.5 6-11z",
    "Temperature": "M10 14V5a2 2 0 1 1 4 0v9a4.2 4.2 0 1 1-4 0z"}

st.set_page_config(page_title="SmogSense", page_icon="🌫️", layout="wide")

if not os.path.exists("models/info.joblib"):
    st.title("SmogSense")
    st.warning("The models are not ready yet. Run the 'Update data' workflow on GitHub first.")
    st.stop()

# ------------------------------------------------------------ load everything
info = joblib.load("models/info.joblib")
table = pd.read_csv("results/comparison.csv", index_col="Model")
df = load_data()
source = open("data/air_source.txt").read()
# A day can be "today" only if its PM2.5 was measured and all features exist
ready = df.index[make_features(df).notna().all(axis=1) & df["pm25_measured"]]
last_reading = ready[-1]
choices = list(ready[::-1][:400])
# Today's average PM2.5 is ready only after midnight. Today can still be used: its AQI is estimated below.
today = pd.Timestamp(pakistan_today())
if today in df.index and 0 < (today - last_reading).days <= 3:
    choices.insert(0, today)

# --------------------------------------------------------- title, tabs, settings
st.html("<div class='name'>SmogSense</div>")
tab1, tab2, tab3, tab4 = st.tabs(["Forecast", "What-if", "How good is it?", "Settings"])
with tab4.container(border=True, key="card_settings"):
    names = [m for m in table.index if m != "Baseline"]
    name = st.selectbox("Model", names, index=names.index(info["best"]))
    day = st.selectbox("Day used as today", choices, format_func=lambda d: f"{d:%d %b %Y}")
    st.caption("Choose an older day to compare its forecast with what really happened.")
    if day < info["test_start"]:
        st.warning("The model learned from this period, so its forecast may look too good.")
model = joblib.load(f"models/{name}.joblib")
next_day = day + pd.Timedelta(days=1)


# ----------------------------------------------------------- helper functions
def predict(features):
    return np.clip(model.predict(features), 0, 500)


def forecast(**changes):
    """Predict the next day's AQI. `changes` replace today's values, e.g. wind_speed=10."""
    recent = df.loc[:day].tail(10).copy()
    for column, value in changes.items():
        recent[column] = recent[column].astype(float)
        recent.loc[day, column] = value
    features = make_features(recent).tail(1)
    return float(predict(features)[0]), features


def picture(svg, name):
    """Streamlit blocks raw SVG drawings, so put the drawing inside an image tag."""
    code = base64.b64encode(svg.encode()).decode()
    return f"<img alt='{name}' src='data:image/svg+xml;base64,{code}'>"


def meter(value):
    """Half-circle AQI meter: one coloured arc for each category and a white marker on the forecast."""
    def point(aqi):  # AQI 0 is the left end of the half circle, AQI 500 the right end
        angle = np.pi * aqi / 500
        return f"{220 - 176 * np.cos(angle):.1f} {206 - 176 * np.sin(angle):.1f}"

    arcs, low = "", 0
    for high, _, colour, _ in CATEGORIES:
        if high == 500:
            colour = "#b3174a"  # a brighter maroon, easier to see on the dark page
        arcs += f"<path d='M{point(low + 2.5)} A176 176 0 0 1 {point(high - 2.5)}' stroke='{colour}' stroke-width='30' fill='none'/>"
        low = high
    x, y = point(value).split()
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 440 246' font-family='Segoe UI, Arial, sans-serif'>{arcs}"
            f"<circle cx='{x}' cy='{y}' r='19' fill='white' stroke='{PAGE}' stroke-width='5'/>"
            f"<text x='220' y='186' text-anchor='middle' font-size='96' font-weight='700' fill='{INK}'>{value:.0f}</text>"
            f"<text x='44' y='238' text-anchor='middle' font-size='15' fill='{GREY}'>0</text>"
            f"<text x='396' y='238' text-anchor='middle' font-size='15' fill='{GREY}'>500</text></svg>")
    return picture(svg, f"AQI {value:.0f} out of 500")


def box(title, value, note):
    icon = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='{ORANGE}' stroke-width='1.8' "
            f"stroke-linecap='round' stroke-linejoin='round'><path d='{ICONS[title]}'/></svg>")
    return (f"<div class='box'>{picture(icon, '')}<div><small>{title}</small><b>{value}</b><small>{note}</small></div></div>")


def badge(value):
    label, colour, _ = category(value)
    return (f"<span style='background:{colour};color:white;padding:5px 16px;border-radius:14px;"
            f"font-weight:600;font-size:1.1rem'>{label}</span>")


def compass(degrees):
    return ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][round(degrees / 45) % 8]


def clean(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor=CARD,
                      paper_bgcolor=CARD, font_color=INK)
    fig.update_xaxes(gridcolor="#31424a", title="")
    fig.update_yaxes(gridcolor="#31424a", title="")
    return fig


# If today's PM2.5 is not complete, first forecast today's AQI from yesterday, then use it to forecast tomorrow
chosen, estimated = day, list(pd.date_range(last_reading, day)[1:])
if day == today:
    # The satellites have not finished today either, so use yesterday's fire count instead of a false 0
    df.loc[today, "fire_count"] = df.loc[today - pd.Timedelta(days=1), "fire_count"]
for missing in estimated:
    day = missing - pd.Timedelta(days=1)
    df["aqi"] = df["aqi"].astype(float)
    df.loc[missing, "aqi"] = round(forecast()[0])
day = chosen

now = df.loc[day]
tomorrow, features = forecast()
advice = category(tomorrow)[2]

st.markdown(f"""<style>
.stApp {{background:{PAGE};}}
[data-testid="stHeader"] {{background:transparent;}}
[data-testid="stMainBlockContainer"] {{max-width:1250px; padding:4.2rem 1.2rem 3rem;}}
.name {{font-size:2rem; font-weight:700; line-height:3rem;}}
[role="tablist"] {{gap:1.6rem;}}
[role="tablist"]::after {{display:none;}}
[role="tab"] p {{font-size:1.05rem !important;}}
[role="tab"][aria-selected="true"] p {{font-weight:700; color:white;}}
[class*="st-key-card"] {{background:{CARD}; border-radius:16px; border-color:transparent; padding:1.3rem 1.5rem;}}
.meter {{text-align:center; line-height:1.5;}}
.meter img {{width:100%; max-width:380px; margin:.6rem 0;}}
.meter small {{color:{GREY}; font-size:.85rem;}}
.boxes {{display:grid; grid-template-columns:repeat(auto-fit, minmax(215px, 1fr)); gap:1rem;}}
.box {{background:{CARD}; border-radius:16px; padding:1.1rem 1.2rem; display:flex; gap:1rem; align-items:center;}}
.box img {{width:52px; padding:11px; border-radius:12px; background:#2c3b42;}}
.box b {{display:block; font-size:1.5rem; line-height:1.3;}}
.box small {{color:{GREY}; font-size:.85rem;}}
@media (min-width:800px) {{[role="tablist"] {{justify-content:flex-end; margin-top:-4rem;}}}}
@media (max-width:799px) {{[role="tablist"] {{gap:.8rem;}} [role="tab"] p {{font-size:.88rem !important;}}}}
</style>""", unsafe_allow_html=True)

# ----------------------------------------------------------- tab 1: tomorrow
with tab1:
    note = f"PM2.5: {source}, last full day {min(day, last_reading):%d %B %Y}."
    days_old = (today - day).days
    if estimated:
        note += f"<br>The {day:%d %B} average is not complete yet, so {now['aqi']:.0f} is the model's estimate."
    if next_day in ready:  # an old day was chosen, so the answer is already known
        note += f"<br>The AQI on {next_day:%d %B} was really <b>{df.loc[next_day, 'aqi']:.0f}</b>."
    elif days_old > 1:
        note += f"<br><b>The latest PM2.5 reading is {days_old} days old.</b>"
    left, right = st.columns([1, 1.45])
    with left.container(border=True, key="card_meter", height="stretch"):
        st.html(f"""<div class="meter">Lahore, {next_day:%A %d %B}<br>{meter(tomorrow)}<br>{badge(tomorrow)}
            <p style="margin:1rem 0 .6rem">{advice}</p>
            {day:%d %b} <b>{now['aqi']:.0f}</b>{" (estimate)" if estimated else ""} &nbsp;→&nbsp; {next_day:%d %b} <b>{tomorrow:.0f}</b><br><small>{note}</small></div>""")

    with right.container(border=True, key="card_trend", height="stretch"):
        st.markdown("**Last 14 days and the forecast**")
        past = df.loc[:day].tail(14)
        past = past["aqi"].where(past["pm25_measured"])
        lowest = max(0, min(past.min(), tomorrow) - 40)
        fig = go.Figure()
        fig.add_scatter(x=past.index, y=past, mode="lines+markers", line=dict(color=ORANGE, width=3), marker_size=6,
                        hovertemplate="%{x|%d %b}: AQI %{y:.0f}<extra></extra>")
        ahead = [min(day, last_reading), *estimated, next_day]  # last real reading, estimated days, forecast
        values = [*df.loc[ahead[:-1], "aqi"], tomorrow]
        fig.add_scatter(x=ahead, y=values, mode="lines+markers+text",
                        line=dict(color=PINK, width=3, dash="dot"), marker=dict(size=[0] + [9] * len(estimated) + [14], opacity=1), text=[""] * (len(ahead) - 1) + [f"<b>{tomorrow:.0f}</b>"],
                        textposition="top center", textfont=dict(size=17, color=INK),
                        hovertemplate="%{x|%d %b}: forecast %{y:.0f}<extra></extra>")
        clean(fig, 430).update_layout(showlegend=False)
        fig.update_xaxes(tickformat="%d %b", showgrid=False, range=[past.index[0] - pd.Timedelta(hours=8), next_day + pd.Timedelta(hours=14)])
        fig.update_yaxes(range=[lowest, max(past.max(), tomorrow) + 50])
        st.plotly_chart(fig, key="trend", config={"displayModeBar": False})

    st.html(f"""<div class="boxes">{box("Wind", f"{now['wind_speed']:.1f} km/h", "from " + compass(now['wind_direction']))}
      {box("Fire hotspots", f"{now['fire_count']:.0f}", "Punjab, yesterday" if day == today else "Punjab, both sides")}
      {box("Humidity", f"{now['humidity']:.0f}%", "daily average")}
      {box("Temperature", f"{now['temperature']:.1f} °C", "daily average")}</div>""")

    left, right = st.columns(2)
    with left.container(border=True, key="card_factors", height="stretch"):
        st.markdown("**What is pushing the forecast up or down**")
        # Give one factor its typical value and see how much the forecast changes
        effect = {}
        for factor, columns in FACTORS.items():
            typical = features.copy()
            typical[columns] = info["typical_day"][columns].values
            effect[factor] = tomorrow - predict(typical)[0]
        effect = pd.Series(effect).sort_values(key=abs)
        fig = go.Figure(go.Bar(x=effect.abs(), y=effect.index, orientation="h", text=[f"{round(v) + 0:+d}" for v in effect],
                               textposition="outside", cliponaxis=False, marker_color=[ORANGE if v > 0 else TEAL for v in effect],
                               hovertemplate="%{y}: %{text} AQI points<extra></extra>"))
        clean(fig, 290).update_xaxes(visible=False, range=[0, max(1, effect.abs().max()) * 1.12])
        st.plotly_chart(fig, key="factors", config={"displayModeBar": False})
        st.caption("Orange raises the AQI, teal lowers it, compared with a typical day.")
    with right.container(border=True, key="card_try", height="stretch"):
        st.markdown("**Try a change**")
        k = str(day)  # a new day puts the sliders back to that day's values
        wind0, fire0 = round(float(now["wind_speed"]), 1), int(now["fire_count"])
        wind = st.slider("Wind speed (km/h)", 0.0, max(40.0, wind0), wind0, key="wind" + k)
        fire = st.slider("Fire hotspots", 0, max(3000, fire0), fire0, key="fire" + k)
        changes = {}
        if wind != wind0:
            changes["wind_speed"] = wind
        if fire != fire0:
            changes["fire_count"] = fire
        changed, _ = forecast(**changes)
        st.markdown(f"The forecast would be <b style='font-size:1.7rem'>{changed:.0f}</b> instead of {tomorrow:.0f}", unsafe_allow_html=True)
        st.caption("This is the pattern the model learned from past days. It does not prove cause and effect.")

# ------------------------------------------------------------ tab 2: what-if
with tab2:
    left, right = st.columns([1.6, 1])
    with left.container(border=True, key="card_inputs", height="stretch"):
        st.markdown("**Type your own values for today**")
        a, b = st.columns(2)
        k = str(day)
        own = {
            "aqi": a.number_input("AQI", 0, 500, int(now["aqi"]), key="a" + k),
            "fire_count": b.number_input("Fire hotspots", 0, 20000, fire0, key="f" + k),
            "wind_speed": a.number_input("Wind speed (km/h)", 0.0, 80.0, wind0, key="w" + k),
            "wind_direction": b.number_input("Wind comes from (0 north, 90 east, 180 south, 270 west)", 0, 360, round(now["wind_direction"]), key="d" + k),
            "humidity": a.number_input("Humidity (%)", 0, 100, round(now["humidity"]), key="h" + k),
            "temperature": b.number_input("Temperature (°C)", -5.0, 55.0, round(float(now["temperature"]), 1), key="t" + k),
        }
        st.caption("Your values change only this box. The first page does not change.")
    own_forecast, _ = forecast(**own)
    with right.container(border=True, key="card_own", height="stretch"):
        st.markdown(f"**Forecast with your values**<div style='font-size:4.5rem;font-weight:700;line-height:1.2'>{own_forecast:.0f}</div>{badge(own_forecast)}",
                    unsafe_allow_html=True)
        st.write("")
        st.write(category(own_forecast)[2])
        st.write(f"On the first page it is **{tomorrow:.0f}**.")

# --------------------------------------------------- tab 3: model comparison
with tab3:
    with st.container(border=True, key="card_table"):
        st.markdown(f"**{info['best']}** was chosen because it had the lowest validation error. "
                    "Baseline means: tomorrow's AQI = today's AQI.")
        st.markdown(f"On the test days, {name} was wrong by **{table.loc[name, 'Test MAE']:.0f} AQI points** on average.")
        st.dataframe(table.T.style.format("{:.2f}"))
    left, right = st.columns([1, 1.3])
    with left.container(border=True, key="card_errors", height="stretch"):
        st.markdown("**Error of each model (RMSE, lower is better)**")
        errors = table[["Train RMSE", "Validation RMSE", "Test RMSE"]].reset_index().melt("Model", var_name="Part", value_name="RMSE")
        fig = px.bar(errors, x="Model", y="RMSE", color="Part", barmode="group", text_auto=".0f",
                     color_discrete_sequence=["#338ced", "#e76624", "#00a888"])
        clean(fig, 340).update_layout(legend=dict(orientation="h", y=1.12, title=""))
        st.plotly_chart(fig, key="errors")
    with right.container(border=True, key="card_tests", height="stretch"):
        st.markdown("**Test days: actual AQI and forecast**")
        tests = pd.read_csv("results/test_forecasts.csv", parse_dates=["date"], index_col="date").asfreq("D")
        fig = px.line(tests[["Actual", name]], color_discrete_sequence=[GREY, ORANGE])
        clean(fig, 340).update_layout(legend=dict(orientation="h", y=1.12, title=""))
        st.plotly_chart(fig, key="tests")
