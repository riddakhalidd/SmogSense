"""STEP 3: train, tune and compare the models.

The days stay in order (no shuffling):
    oldest 70%  training    learn and tune
    next 15%    validation  choose the best model
    last 15%    test        final score on days the model has never seen
"""
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from aqi import category
from fetch_data import pakistan_today
from prepare_data import load_data, training_table

# name: (model, settings to try)
MODELS = {
    "Random Forest": (RandomForestRegressor(random_state=42), {
        "n_estimators": [150, 300],
        "max_depth": [4, 6, 8, 12],
        "min_samples_leaf": [2, 5, 10, 15],
        "max_features": [0.3, 0.6, 0.9]}),
    "XGBoost": (XGBRegressor(random_state=42), {
        "n_estimators": [100, 200, 400],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.02, 0.05, 0.1],
        "subsample": [0.7, 1.0],
        "min_child_weight": [1, 5, 10]}),
    "SVR": (make_pipeline(StandardScaler(), SVR()), {   # SVR needs scaled inputs
        "svr__C": [1, 10, 50, 100, 300],
        "svr__gamma": [0.001, 0.003, 0.01, 0.03, 0.1],
        "svr__epsilon": [1, 5, 10]}),
}


def rmse(actual, predicted):
    return mean_squared_error(actual, predicted) ** 0.5


def category_accuracy(actual, predicted):
    same = [category(a)[0] == category(p)[0] for a, p in zip(actual, predicted)]
    return 100 * np.mean(same)


def main():
    df = load_data()
    df = df[df.index < pd.Timestamp(pakistan_today())]  # today is not finished yet
    x, y = training_table(df)
    if len(x) < 300:
        raise SystemExit(f"Only {len(x)} usable days found. At least 300 are needed.")
    a, b = int(len(x) * 0.70), int(len(x) * 0.85)
    x_train, x_val, x_test = x[:a], x[a:b], x[b:]
    y_train, y_val, y_test = y[:a], y[a:b], y[b:]

    def row(train, val, test, seconds, ms, size):
        return {"Train RMSE": rmse(y_train, train), "Validation RMSE": rmse(y_val, val),
                "Test RMSE": rmse(y_test, test), "Test MAE": mean_absolute_error(y_test, test),
                "Test R2": r2_score(y_test, test), "Category accuracy %": category_accuracy(y_test, test),
                "Training time (s)": seconds, "Prediction time (ms)": ms, "Model size (KB)": size}

    # Baseline: tomorrow's AQI = today's AQI
    table = {"Baseline": row(x_train["aqi_today"], x_val["aqi_today"], x_test["aqi_today"], 0, 0, 0)}
    forecasts = pd.DataFrame({"Actual": y_test, "Baseline": x_test["aqi_today"]})
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    for name, (model, settings) in MODELS.items():
        print("Tuning", name)
        # Try 25 random combinations; each is checked on 5 later time periods
        search = RandomizedSearchCV(model, settings, n_iter=25, cv=TimeSeriesSplit(5), random_state=42,
                                    scoring="neg_root_mean_squared_error", n_jobs=-1)
        search.fit(x_train, y_train)
        print("   best settings:", search.best_params_)
        model = search.best_estimator_

        start = time.perf_counter()
        model.fit(x_train, y_train)
        seconds = time.perf_counter() - start
        start = time.perf_counter()
        for _ in range(20):
            model.predict(x_test[:1])
        ms = (time.perf_counter() - start) / 20 * 1000
        file = f"models/{name}.joblib"
        joblib.dump(model, file)

        forecasts[name] = model.predict(x_test)
        table[name] = row(model.predict(x_train), model.predict(x_val), forecasts[name],
                          seconds, ms, os.path.getsize(file) / 1024)

    table = pd.DataFrame(table).T.rename_axis("Model").round(2)
    best = table.drop("Baseline")["Validation RMSE"].idxmin()
    table.to_csv("results/comparison.csv")
    forecasts.index = forecasts.index + pd.Timedelta(days=1)  # the day being forecast
    forecasts.round(1).to_csv("results/test_forecasts.csv", index_label="date")
    joblib.dump({"best": best, "typical_day": x_train.median(), "test_start": x_test.index[0]}, "models/info.joblib")
    print("\n" + table.T.to_string())
    print("\nBest model (lowest validation error):", best)
    draw_charts(df, table, forecasts, best)


def draw_charts(df, table, forecasts, best):
    def save(name):
        plt.tight_layout()
        plt.savefig(f"results/{name}.png", dpi=150)
        plt.close()

    df["aqi"].plot(figsize=(11, 4), lw=0.9, title="Daily AQI in Lahore", ylabel="AQI", xlabel="")
    save("1_aqi_over_time")

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    month = df.groupby(df.index.month)
    month["aqi"].mean().plot.bar(ax=top, color="#257de0", title="Average AQI by month")
    month["fire_count"].mean().plot.bar(ax=bottom, color="#f47230", title="Average fire hotspots per day", xlabel="Month", rot=0)
    save("2_seasons")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    tomorrow = df["aqi"].shift(-1)
    left.scatter(df["fire_count"], tomorrow, s=8, alpha=0.5, color="#f47230")
    left.set(title="Fires today and AQI tomorrow", xlabel="Fire hotspots", ylabel="AQI tomorrow", xscale="symlog", xlim=0)
    right.scatter(df["wind_speed"], tomorrow, s=8, alpha=0.5, color="#257de0")
    right.set(title="Wind today and AQI tomorrow", xlabel="Wind speed (km/h)")
    save("3_fires_and_wind")

    errors = table[["Train RMSE", "Validation RMSE", "Test RMSE"]]
    errors.plot.bar(figsize=(9, 4.5), rot=0, color=["#257de0", "#f47230", "#00b894"], xlabel="",
                    title="Error of each model (lower is better)", ylabel="RMSE (AQI points)")
    save("4_model_errors")

    forecasts.asfreq("D")[["Actual", best]].plot(figsize=(11, 4), color=["#191919", "#f47230"], xlabel="",
                                                 title=f"Test days: actual AQI and {best} forecast", ylabel="AQI")
    save("5_test_forecast")
    print("Table and charts saved in the results folder.")


if __name__ == "__main__":
    main()
