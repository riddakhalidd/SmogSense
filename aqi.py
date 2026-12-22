"""Converts PM2.5 to AQI (US EPA scale, 2024) and gives the category name."""

# (PM2.5 from, PM2.5 to, AQI from, AQI to)
TABLE = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
]

# (highest AQI, name, colour, advice)
CATEGORIES = [
    (50, "Good", "#00a651", "Air is clean. Enjoy outdoor activities."),
    (100, "Moderate", "#c9a800", "Fine for most people."),
    (150, "Unhealthy for Sensitive Groups", "#e86f00", "Children, older adults and asthma patients should limit time outdoors."),
    (200, "Unhealthy", "#e03131", "Everyone should limit long outdoor activity."),
    (300, "Very Unhealthy", "#8f3f97", "Avoid outdoor activity. Wear an N95 mask outside."),
    (500, "Hazardous", "#7e0023", "Stay indoors and keep windows closed."),
]


def pm25_to_aqi(pm):
    if pm != pm:  # missing value (NaN)
        return pm
    pm = int(pm * 10 + 1e-6) / 10  # EPA rule: keep one decimal
    for pm_low, pm_high, aqi_low, aqi_high in TABLE:
        if pm <= pm_high:
            return round((aqi_high - aqi_low) / (pm_high - pm_low) * (pm - pm_low) + aqi_low)
    return 500  # the scale ends at 500


def category(aqi):
    """Returns (name, colour, advice)."""
    for highest, name, colour, advice in CATEGORIES:
        if round(aqi) <= highest:
            return name, colour, advice
    return CATEGORIES[-1][1:]
