"""STEP 2: merge the three files by date, clean them and make the features."""
import numpy as np
import pandas as pd

from aqi import pm25_to_aqi

# Each factor and the feature columns that belong to it
FACTORS = {
    "Recent AQI": ["aqi_today", "aqi_1_day_ago", "aqi_2_days_ago", "aqi_7_day_average"],
    "Fire hotspots": ["fires_today", "fires_3_day_average"],
    "Wind speed": ["wind_speed"],
    "Wind direction": ["wind_east", "wind_north"],
    "Temperature": ["temperature"],
    "Humidity": ["humidity"],
    "Time of year": ["season_sin", "season_cos"],
}
FEATURES = [column for columns in FACTORS.values() for column in columns]


def load_data():
    """Merge and clean. Returns one row per day."""
    files = [pd.read_csv(f"data/{name}.csv", parse_dates=["date"], index_col="date")
             for name in ("air", "weather", "fires")]
    df = pd.concat(files, axis=1).sort_index().asfreq("D")
    # Outliers: values that are physically impossible are sensor faults
    df["pm25"] = df["pm25"].where(df["pm25"].between(0.1, 1000))
    df["pm25_measured"] = df["pm25"].notna()
    # Missing values: copy the last known value, for at most 3 days
    df = df.ffill(limit=3)
    df["aqi"] = df["pm25"].apply(pm25_to_aqi)
    return df


def make_features(df):
    """Every feature uses only today and past days, never the future."""
    x = pd.DataFrame(index=df.index)
    x["aqi_today"] = df["aqi"]
    x["aqi_1_day_ago"] = df["aqi"].shift(1)
    x["aqi_2_days_ago"] = df["aqi"].shift(2)
    x["aqi_7_day_average"] = df["aqi"].rolling(7).mean()
    # log, because 1000 fires are not 100 times worse than 10
    x["fires_today"] = np.log1p(df["fire_count"])
    x["fires_3_day_average"] = x["fires_today"].rolling(3).mean()
    x["wind_speed"] = df["wind_speed"]
    # sin and cos, so that 359 degrees and 1 degree are close to each other
    x["wind_east"] = np.sin(np.radians(df["wind_direction"]))
    x["wind_north"] = np.cos(np.radians(df["wind_direction"]))
    x["temperature"] = df["temperature"]
    x["humidity"] = df["humidity"]
    # Same idea for the date: 31 December is next to 1 January
    x["season_sin"] = np.sin(2 * np.pi * df.index.dayofyear / 365.25)
    x["season_cos"] = np.cos(2 * np.pi * df.index.dayofyear / 365.25)
    return x[FEATURES]


def training_table(df):
    """x = today's features, y = tomorrow's AQI. Filled-in PM2.5 days are left out."""
    x = make_features(df)
    y = df["aqi"].shift(-1)
    measured = df["pm25_measured"] & df["pm25_measured"].shift(-1, fill_value=False)
    good = x.notna().all(axis=1) & y.notna() & measured
    return x[good], y[good]
