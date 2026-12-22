# Smogsense

Tomorrow's AQI for Lahore. Machine Learning (CSC 354) CEP, Fall 2026.
Iman Sajid, Rida Khalid.

| File | Job |
|---|---|
| `fetch_data.py` | Step 1: downloads air quality, weather and fires |
| `prepare_data.py` | Step 2: merges, cleans and makes features |
| `train_models.py` | Step 3: trains, tunes and compares the models |
| `app.py` | Step 4: dashboard |
| `aqi.py` | PM2.5 to AQI and category names |
| `.github/workflows/update.yml` | Runs step 1 every hour on GitHub. Runs step 3 the first time |

The comparison table and charts are in `results/`.
