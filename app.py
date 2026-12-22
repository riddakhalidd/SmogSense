"""STEP 4: the dashboard. Start it with:  python -m streamlit run app.py"""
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

INK, GREY, TEAL, ORANGE = "#1d272d", "#5a666e", "#1f6f78", "#c65a11"

st.set_page_config(page_title="Smogsense", page_icon="🌫️", layout="wide")
# White boxes and less empty space at the top
st.markdown("""<style>
[class*="st-key-card"] {background:#fff; border-radius:10px;}
.block-container {padding-top:3rem; max-width:1250px;}
</style>""", unsafe_allow_html=True)

if not os.path.exists("models/info.joblib"):
    st.title("Smogsense")
    st.warning("The models are not ready yet. Run the 'Update data' workflow on GitHub first.")
    st.stop()

# ------------------------------------------------------------ load everything
info = joblib.load("models/info.joblib")
table = pd.read_csv("results/comparison.csv", index_col="Model")
df = load_data()
source = open("data/air_source.txt").read()
# A day can be "today" only if its PM2.5 was measured and all features exist
ready = df.index[make_features(df).notna().all(axis=1) & df["pm25_measured"]]

# -------------------------------------------------------------------- header
left, right = st.columns([5, 1], vertical_alignment="bottom")
left.title("Smogsense")
with right.popover("Settings", width="stretch"):
    names = [m for m in table.index if m != "Baseline"]
    name = st.selectbox("Model", names, index=names.index(info["best"]))
    day = st.selectbox("Day used as today", ready[::-1][:400], format_func=lambda d: f"{d:%d %b %Y}")
    if day < info["test_start"]:
        st.warning("The model learned from this period, so its forecast may look too good.")
model = joblib.load(f"models/{name}.joblib")
next_day = day + pd.Timedelta(days=1)
st.caption(f"Air quality forecast for Lahore. Data of {day:%d %B %Y}. PM2.5: {source}.")

days_old = (pd.Timestamp(pakistan_today()) - ready[-1]).days
if day == ready[-1] and days_old > 1:
    st.warning(f"The latest PM2.5 reading is {days_old} days old, so this forecast is for {next_day:%d %B}, not for tomorrow.")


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


def meter(value):
    """Half-circle AQI meter with one colour for each category."""
    steps, low = [], 0
    for high, _, colour, _ in CATEGORIES:
        steps.append({"range": [low, high], "color": colour, "line": {"color": "white", "width": 3}})
        low = high
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(value), number={"font": {"size": 72, "color": INK, "weight": 700}},
        gauge={"axis": {"range": [0, 500], "tickvals": [0, 100, 200, 300, 500], "tickfont": {"color": GREY}},
               "bar": {"color": "rgba(0,0,0,0)"}, "borderwidth": 0, "steps": steps,
               "threshold": {"value": value, "thickness": 1, "line": {"color": INK, "width": 6}}}))
    fig.update_layout(height=240, margin=dict(l=30, r=30, t=30, b=5), paper_bgcolor="white")
    st.plotly_chart(fig, key="meter", config={"displayModeBar": False})


def badge(value):
    label, colour, _ = category(value)
    return (f"<span style='background:{colour};color:white;padding:5px 16px;border-radius:14px;"
            f"font-weight:600;font-size:1.1rem'>{label}</span>")


def compass(degrees):
    return ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][round(degrees / 45) % 8]


def clean(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      paper_bgcolor="white", font_color=INK)
    fig.update_xaxes(gridcolor="#e8ecee", title="")
    fig.update_yaxes(gridcolor="#e8ecee", title="")
    return fig


now = df.loc[day]
tomorrow, features = forecast()
tab1, tab2, tab3 = st.tabs(["Tomorrow", "What-if", "How good is it?"])

# ----------------------------------------------------------- tab 1: tomorrow
with tab1:
    left, right = st.columns([1, 1.6])
    with left.container(border=True, key="card_meter", height="stretch"):
        st.markdown(f"**Forecast for {next_day:%A, %d %B}**")
        meter(tomorrow)
        st.markdown(f"<div style='text-align:center'>{badge(tomorrow)}<p style='margin:14px 0 0'>Today is <b>{now['aqi']:.0f}</b></p></div>",
                    unsafe_allow_html=True)
        st.markdown(f"<div style='text-align:center;color:{GREY}'>{category(tomorrow)[2]}</div>", unsafe_allow_html=True)
        if next_day in ready:  # an old day was chosen, so the answer is already known
            st.markdown(f"<div style='text-align:center'>Actual AQI on that day: <b>{df.loc[next_day, 'aqi']:.0f}</b></div>", unsafe_allow_html=True)

    with right.container(border=True, key="card_trend", height="stretch"):
        st.markdown("**Last 14 days and the forecast**")
        past = df.loc[:day].tail(14)
        past = past["aqi"].where(past["pm25_measured"])
        fig = go.Figure()
        fig.add_scatter(x=past.index, y=past, mode="lines+markers", line=dict(color=TEAL, width=3), marker_size=6,
                        hovertemplate="%{x|%d %b}: AQI %{y:.0f}<extra></extra>")
        colour = category(tomorrow)[1]
        fig.add_scatter(x=[day, next_day], y=[now["aqi"], tomorrow], mode="lines+markers+text",
                        line=dict(color=colour, width=3, dash="dot"), marker_size=[0, 13], text=["", f"<b>{tomorrow:.0f}</b>"],
                        textposition="top center", textfont=dict(size=17, color=INK),
                        hovertemplate="%{x|%d %b}: forecast %{y:.0f}<extra></extra>")
        clean(fig, 350).update_layout(showlegend=False)
        fig.update_xaxes(tickformat="%d %b", range=[past.index[0] - pd.Timedelta(hours=12), next_day + pd.Timedelta(hours=18)])
        fig.update_yaxes(range=[max(0, min(past.min(), tomorrow) - 40), max(past.max(), tomorrow) + 50])
        st.plotly_chart(fig, key="trend", config={"displayModeBar": False})

    with st.container(border=True, key="card_today"):
        a, b, c, d = st.columns(4)
        a.metric("Wind", f"{now['wind_speed']:.1f} km/h", f"from {compass(now['wind_direction'])}", delta_color="off", delta_arrow="off")
        b.metric("Fire hotspots", f"{now['fire_count']:.0f}", "Punjab, both sides", delta_color="off", delta_arrow="off")
        c.metric("Humidity", f"{now['humidity']:.0f}%")
        d.metric("Temperature", f"{now['temperature']:.1f} °C")

    left, right = st.columns([1.25, 1])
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
        st.caption("Your values change only this box. The first page always uses the real data.")
    own_forecast, _ = forecast(**own)
    with right.container(border=True, key="card_own", height="stretch"):
        st.markdown(f"**Forecast with your values**<div style='font-size:4.5rem;font-weight:700;line-height:1.2'>{own_forecast:.0f}</div>{badge(own_forecast)}",
                    unsafe_allow_html=True)
        st.write("")
        st.write(category(own_forecast)[2])
        st.write(f"With the real data it is **{tomorrow:.0f}**.")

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
                     color_discrete_sequence=["#257de0", "#f47230", "#00b894"])
        clean(fig, 340).update_layout(legend=dict(orientation="h", y=1.12, title=""))
        st.plotly_chart(fig, key="errors")
    with right.container(border=True, key="card_tests", height="stretch"):
        st.markdown("**Test days: actual AQI and forecast**")
        tests = pd.read_csv("results/test_forecasts.csv", parse_dates=["date"], index_col="date").asfreq("D")
        fig = px.line(tests[["Actual", name]], color_discrete_sequence=[INK, ORANGE])
        clean(fig, 340).update_layout(legend=dict(orientation="h", y=1.12, title=""))
        st.plotly_chart(fig, key="tests")
