# How VayuVaani works

A seven-step guide to the project, from raw sensor data to advice people can act on. The same guide, with live numbers, is on the **How it works** page in the app.

## The 60-second version

Most people find out the air is bad only after they've breathed it. VayuVaani **collects** hourly pollution, weather and fire data for Bengaluru, **cleans** it, and turns it into **clues**. A **LightGBM** model that learned from years of history forecasts PM2.5 for every station 48 hours ahead, with a **range** showing how sure it is and the **reasons** behind it. It then turns that into **health advice** for the people most at risk, in English, Kannada or Hindi.

Tested on 65,174 forecasts it never saw while learning: average error 10.6 µg/m³, 24% better than assuming the air stays the same, AQI category right 76% of the time.

## The seven steps

| Step | What happens | Tools | Code |
|---|---|---|---|
| 1. Collect | Hourly PM2.5/PM10 from CPCB and KSPCB stations (OpenAQ), weather history and forecasts (Open-Meteo), satellite fires (NASA FIRMS) | OpenAQ API, Open-Meteo API, NASA FIRMS, requests | `src/vayuvaani/sources/` |
| 2. Clean | Drop impossible, stuck and spike readings; align every source on the same hourly clock; fill gaps up to 3 hours | pandas | `src/vayuvaani/pipeline.py` |
| 3. Features | Turn data into clues: PM2.5 now and its 3, 6 and 24-hour averages, trend, wind, rain, humidity, temperature, hour, weekday, season, fires, festivals (46 clues) | pandas, NumPy | `src/vayuvaani/features.py` |
| 4. Learn | LightGBM builds up to 600 small decision trees per model, each correcting the last; it predicts the change from the current reading | LightGBM, scikit-learn | `src/vayuvaani/model.py` |
| 5. Range | Five quantile models give a likely value with a low and high estimate; calibration on past errors keeps the 80% range honest | Quantile regression, conformal calibration | `src/vayuvaani/model.py` |
| 6. Explain | SHAP measures how much each clue pushed a forecast up or down, turned into plain sentences and what-if scenarios | SHAP (LightGBM TreeSHAP) | `src/vayuvaani/explain.py` |
| 7. Act | PM2.5 to CPCB AQI categories, 48-hour city and station views, cleanest hours outside, advice for each group in three languages, read aloud | HTML, CSS, JavaScript, gTTS | `src/vayuvaani/app/` |

## When zero stations are reporting

Sometimes the official data feed pauses and no station sends a reading for hours. VayuVaani treats this as a normal state, not a crash:

- **Detect:** if no station has a PM2.5 reading from the last 6 hours, the forecast step stops with a specific "zero stations reporting" result (`NoFreshData` in `src/vayuvaani/forecast.py`) and records it in `reports/outage.json`.
- **Keep:** the previous forecast and station list stay exactly as they were, so the app never goes blank.
- **Tell:** the app shows a "Zero stations reporting right now" notice with the time of the last reading. The headline switches to the live CAMS model estimate, or says "at the last reading" if that is unavailable.
- **Retry:** the desktop app checks again every 15 minutes (instead of 30) and clears the notice by itself when readings return.
- **Web version:** the hourly build keeps the site that is already live instead of failing, and leaves a warning in the GitHub Actions run.

## Project roadmap

| Phase | Status | What it covers |
|---|---|---|
| 1. Data pipeline | Built | Station readings, weather and fire data, cleaned and aligned |
| 2. Forecasting model | Built | LightGBM quantile models, calibrated ranges, tested against persistence |
| 3. Explanations and advice | Built | SHAP reasons, what-if scenarios, advice for each group in three languages with voice |
| 4. Desktop and web app | Built | Self-updating desktop app with graphics tiers, hourly web version for phones |
| 5. Every ward | Next | Estimate air for wards without a station from nearby stations (kriging) and land use |
| 6. SMS and missed-call alerts | Next | Alerts by ward and language for people without smartphones; citizen reports |

## Words to know

- **PM2.5**: particles 2.5 micrometres or smaller, about 30 times thinner than a hair. They reach deep into the lungs and blood.
- **µg/m³**: micrograms of particles in one cubic metre of air.
- **AQI**: Air Quality Index, a 0–500 scale with six CPCB categories from Good to Severe.
- **Station**: a government monitor (CPCB or KSPCB) that measures the air every hour.
- **Ward**: the smallest local-government area of the city. Ward-level estimates are the next phase.
- **Persistence**: the simplest forecast, "it will stay the same". The baseline VayuVaani must beat.
- **MAE**: mean absolute error, the average size of a forecast's mistake. Lower is better.
- **Quantile**: a cut-off in the possible outcomes; the 10% and 90% quantiles give the ends of the range.
- **SHAP**: a method that measures how much each input pushed one forecast up or down.
- **LightGBM**: a fast machine-learning library that builds many small decision trees, each correcting the last.
