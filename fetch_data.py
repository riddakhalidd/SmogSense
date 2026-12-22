"""STEP 1: download the three data sources and save them as daily CSV files.

data/air.csv      PM2.5            OpenAQ (if a key is given) or Open-Meteo
data/weather.csv  weather          Open-Meteo
data/fires.csv    fire hotspots    NASA FIRMS satellite

The first run downloads everything since August 2022. Later runs download only
the last days and add them to the files.
"""
import io
import os
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

LAT, LON = 31.5497, 74.3436          # Lahore
FIRE_AREA = "72.0,29.5,77.0,33.0"    # Punjab, both sides of the border (west,south,east,north)
START = date(2022, 8, 5)             # Open-Meteo PM2.5 history starts in August 2022
PLACE = {"latitude": LAT, "longitude": LON, "timezone": "Asia/Karachi"}


def pakistan_today():
    return (datetime.now(timezone.utc) + timedelta(hours=5)).date()


def read_key(name):
    """Read a key from GitHub Secrets (environment) or from a local .env file."""
    if os.environ.get(name):
        return os.environ[name].strip()
    if os.path.exists(".env"):
        for line in open(".env", encoding="utf-8-sig"):
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip()
    return ""


def get(url, params=None, headers=None):
    """Open a web address. Try 4 times because the internet can drop."""
    for attempt in range(4):
        try:
            reply = requests.get(url, params=params, headers=headers, timeout=90)
            if reply.status_code == 200:
                return reply
            problem = f"HTTP {reply.status_code} {reply.text[:150]}"
        except requests.RequestException as error:
            problem = type(error).__name__
        time.sleep(5 * (attempt + 1))
    raise SystemExit(f"STOPPED: {url.split('/')[2]} did not answer. {problem}")


def periods(start, end, days):
    """Split a long period into short ones, because the sites limit each request."""
    while start <= end:
        stop = min(start + timedelta(days=days - 1), end)
        yield start, stop
        start = stop + timedelta(days=1)


def hourly_table(reply):
    table = pd.DataFrame(reply.json()["hourly"])
    table["date"] = pd.to_datetime(table.pop("time")).dt.normalize()
    return table


# ------------------------------------------------------------ air quality
def air_from_openmeteo(start, today):
    parts = [hourly_table(get("https://air-quality-api.open-meteo.com/v1/air-quality",
                              {**PLACE, "hourly": "pm2_5", "start_date": a, "end_date": b}))
             for a, b in periods(start, today, 365)]
    return pd.concat(parts).groupby("date")["pm2_5"].mean().rename("pm25")


def air_from_openaq(start, today, key):
    """Daily PM2.5 from ground monitors near Lahore. If several exist, take the middle value."""
    site, head = "https://api.openaq.org/v3", {"X-API-Key": key}
    stations = get(f"{site}/locations", {"coordinates": f"{LAT},{LON}", "radius": 25000,
                                         "parameters_id": 2, "limit": 1000}, head).json()["results"]
    stations = [s for s in stations if s.get("datetimeFirst") and s.get("datetimeLast")]
    # Keep the 8 stations that have been running the longest
    stations.sort(key=lambda s: pd.Timestamp(s["datetimeLast"]["utc"]) - pd.Timestamp(s["datetimeFirst"]["utc"]),
                  reverse=True)
    rows = []
    for station in stations[:8]:
        for sensor in station["sensors"]:
            if sensor["parameter"]["id"] != 2:  # 2 = PM2.5
                continue
            for a, b in periods(start, today, 365):
                days = get(f"{site}/sensors/{sensor['id']}/days",
                           {"date_from": a, "date_to": b, "limit": 1000}, head).json()["results"]
                rows += [(d["period"]["datetimeFrom"]["local"][:10], d["value"]) for d in days]
        print("   ", station["name"])
    table = pd.DataFrame(rows, columns=["date", "pm25"])
    table["date"] = pd.to_datetime(table["date"])
    table = table[table["pm25"].between(0.1, 1000) & (table["date"] >= pd.Timestamp(start))]
    return table.groupby("date")["pm25"].median()


# ---------------------------------------------------------------- weather
def weather(start, today):
    ask = {**PLACE, "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m"}
    parts = [hourly_table(get("https://archive-api.open-meteo.com/v1/archive",
                              {**ask, "start_date": a, "end_date": b}))
             for a, b in periods(start, today - timedelta(days=11), 365)]
    # The archive is a few days late, so the last 10 days and today come from the forecast service
    parts.append(hourly_table(get("https://api.open-meteo.com/v1/forecast",
                                  {**ask, "past_days": 10, "forecast_days": 1})))
    h = pd.concat(parts)
    # Direction is an angle: the average of 350 and 10 degrees must be 0, not 180.
    # So average the east and north parts, then turn them back into an angle.
    angle = np.radians(h["wind_direction_10m"])
    h["east"], h["north"] = np.sin(angle), np.cos(angle)
    day = h.groupby("date").mean()
    return pd.DataFrame({"temperature": day["temperature_2m"], "humidity": day["relative_humidity_2m"],
                         "wind_speed": day["wind_speed_10m"],
                         "wind_direction": np.degrees(np.arctan2(day["east"], day["north"])) % 360})


# ------------------------------------------------------------------ fires
def fires(start, today, key):
    site = "https://firms.modaps.eosdis.nasa.gov/api"
    listing = pd.read_csv(io.StringIO(get(f"{site}/data_availability/csv/{key}/ALL").text))
    if "data_id" not in listing:
        raise SystemExit("STOPPED: NASA did not accept the key. Check FIRMS_MAP_KEY in the .env file.")
    # SP = final data (older days), NRT = quick data (recent days)
    last_final = date.fromisoformat(listing.set_index("data_id").loc["VIIRS_NOAA20_SP", "max_date"])
    jobs = [("VIIRS_NOAA20_SP", a, b) for a, b in periods(start, min(last_final, today), 5)]
    jobs += [("VIIRS_NOAA20_NRT", a, b) for a, b in periods(max(start, last_final + timedelta(days=1)), today, 5)]
    os.makedirs("data/fire_parts", exist_ok=True)
    counts = []
    for number, (source, a, b) in enumerate(jobs, 1):
        file = f"data/fire_parts/{source}_{a}_{b}.csv"
        if os.path.exists(file):  # already downloaded earlier
            text = open(file).read()
        else:
            text = get(f"{site}/area/csv/{key}/{source}/{FIRE_AREA}/{(b - a).days + 1}/{a}").text
            if not text.startswith("latitude"):
                raise SystemExit(f"STOPPED: NASA said: {text[:150]}")
            if source.endswith("SP"):
                open(file, "w").write(text)
        found = pd.read_csv(io.StringIO(text))
        found = found[found["confidence"] != "l"]  # drop low-confidence detections
        per_day = found.groupby("acq_date").size()
        counts.append(per_day.reindex([str(d.date()) for d in pd.date_range(a, b)], fill_value=0))
        if number % 25 == 0 or number == len(jobs):
            print(f"    {number} of {len(jobs)} requests done")
    total = pd.concat(counts).rename("fire_count").rename_axis("date")
    total.index = pd.to_datetime(total.index)
    return total


# ------------------------------------------------------- old data + new data
def start_date(file):
    """First day to download: 10 days before the last saved day, or START the first time."""
    if not os.path.exists(file):
        return START
    last_day = pd.read_csv(file, parse_dates=["date"])["date"].max().date()
    return max(START, last_day - timedelta(days=10))


def save(new, file):
    """Newly downloaded days replace the same days in the saved file."""
    if os.path.exists(file):
        old = pd.read_csv(file, parse_dates=["date"], index_col="date")
        new = pd.DataFrame(new)
        new = pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
    new.round(2).to_csv(file)


if __name__ == "__main__":
    nasa_key, openaq_key = read_key("FIRMS_MAP_KEY"), read_key("OPENAQ_API_KEY")
    if not nasa_key:
        raise SystemExit("STOPPED: FIRMS_MAP_KEY is missing. Add it in GitHub Secrets.")
    today = pakistan_today()
    os.makedirs("data", exist_ok=True)

    source = "OpenAQ ground monitors" if openaq_key else "Open-Meteo (CAMS computer model)"
    if os.path.exists("data/air_source.txt") and open("data/air_source.txt").read() != source:
        raise SystemExit("STOPPED: the PM2.5 source changed. Delete data/air.csv and data/air_source.txt, "
                         "then download and train again.")
    print("1/3 Air quality from", source)
    start = start_date("data/air.csv")
    air = air_from_openaq(start, today, openaq_key) if openaq_key else air_from_openmeteo(start, today)
    if air.empty and not os.path.exists("data/air.csv"):
        raise SystemExit("STOPPED: OpenAQ has no PM2.5 data for Lahore.")
    save(air, "data/air.csv")
    open("data/air_source.txt", "w").write(source)
    print("2/3 Weather from Open-Meteo")
    save(weather(start_date("data/weather.csv"), today), "data/weather.csv")
    print("3/3 Fires from NASA FIRMS")
    save(fires(start_date("data/fires.csv"), today, nasa_key), "data/fires.csv")
    print("Data saved in the data folder.")
