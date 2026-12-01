# 🚨 NYC Motor Vehicle Crashes 2024

**When and where do crashes happen, why, and who gets hurt?**

A data-exploration project on **91,317 police-reported crashes in New York City (2024)**: a clean, readable cleaning pipeline, an analysis notebook that answers eight questions, and an interactive Streamlit dashboard.

> Built for the Data Exploration final project, ITI AI & ML track.

---

## ✨ What's inside

| File | What it is |
|---|---|
| `nyc_crashes_simple.ipynb` | Cleaning pipeline and analysis. Every step has a short **What / Why** above the code and an **Insight** below it. |
| `app.py` | Interactive Streamlit dashboard with filters, maps and auto-written findings. |
| `charts.py` | Chart functions shared by the dashboard (one place for every chart style). |
| `data/raw/` | The original CSV from NYC Open Data (**not in the repo**, see below). |
| `data/clean/` | Cleaned tables written by the notebook and read by the app. |
| `pyproject.toml`, `uv.lock` | Exact package versions, managed with [uv](https://docs.astral.sh/uv/). |

---

## 🔎 The eight questions

| # | Question | Short answer |
|---|---|---|
| Q1 | When do crashes happen? | Peak at **16:00 to 17:00** and on **Fridays**. Season barely matters (about 6% between months). |
| Q2 | Are the busiest hours the most dangerous? | **No.** Injury rate peaks at **18:00 to 21:00** (about 49 to 50%), not at the busiest hours (about 46%). |
| Q3 | Which boroughs and streets? | **Brooklyn** has the most crashes, the **Bronx** the highest injury rate (45.3%). Highways and parkways lead the street list. |
| Q4 | Where are the hot spots? | Bruckner Boulevard and West Fordham Road (Bronx) are the busiest ~100 m spots. |
| Q5 | Which causes hurt most? | Driver inattention is the most **common** (about 26% of crashes) but hurts at the average rate. **Failure to yield (72%)** and **traffic-control violations (66%)** are far more injurious. |
| Q6 | Who gets hurt, who dies? | Motorists are hurt most often, but a harmed **pedestrian is about 4x more likely to die** (1.27% vs 0.30%). |
| Q7 | Bikes, e-bikes, motorcycles? | Bike (85%) and e-bike (84%) crashes almost always injure someone, against 38% for the rest. **Motorcycles are the deadliest** (about 11 fatal crashes per 1,000 vs about 2). |
| Q8 | Does the high-risk-hours pattern hold in every borough? | **Yes.** The injury rate is higher in the 14:00 to 22:59 window in all five boroughs (+5.5 to +7.9 points). No single borough drives it. |

> These are descriptive results from one year of data. They show **where crashes are recorded**, not which place is riskier per car (there is no traffic-volume data).

---

##  The cleaning pipeline in one table

The rule: **nothing is deleted. Problems are flagged, not removed.** All 91,317 crashes survive.

| Column | Problem | Decision | Why |
|---|---|---|---|
| `crash_date`, `crash_time` | Two text columns | Merged into `crash_datetime`, added `hour`, `weekday`, `month` | One real datetime is easy to group |
| `crash_time` = `00:00` | 32x spike, rounded times | Kept, flagged `time_is_midnight`, analysed by hour only | Cannot tell a real midnight crash from a default |
| `zip_code` | Float, missing values | Converted to text | It is a label, not a number |
| `latitude`, `longitude` | 7.8% missing, 528 zeros | Invalid points become missing, row kept, `has_location` flag | The rest of the row is still correct |
| `borough` | 28.5% missing | Filled from coordinates with a 5-nearest-neighbours vote, **only when all 5 agree**. `borough_source` = reported / inferred / unknown | About 99.9% accurate in cross-validation, and near-border points are never guessed |
| `on_street_name`, `off_street_name` | Each filled when the other is empty | Merged into one `street` | Recovers the street for every crash |
| `contributing_factor_vehicle_1..5` | Blank vs "Unspecified" vs named | Kept as three labels, plus a long table over all 5 vehicles | Blank crashes are mostly pedestrian crashes, so merging would hide that |
| `vehicle_type_code1..5` | 655 free-text spellings | 11 groups with simple keyword rules | A few readable rules fix many typos |

Full reasoning, with the evidence for each decision, is in the notebook.

---

##  The dashboard

Seven tabs, all driven by the sidebar filters (dates, boroughs, hours, and two data-quality switches):

- ** Overview**: headline numbers, findings written automatically from the current selection, and the hour chart.
- ** When**: crashes per day by weekday and month, and weekday x hour heatmaps.
- ** Where**: borough comparison, top streets, density and fatal-crash maps, busiest spots.
- ** Why**: most common vs most injurious causes.
- ** Who**: injury and death risk per road user, bikes / e-bikes / motorcycles, vehicle groups.
- ** Inside boroughs**: tests whether the high-risk-hours pattern holds in each borough.
- ** Data & method**: data-quality numbers, cleaning rules, limits, CSV download.

---

## 🚀 Run it yourself

### 1. Get the code
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2. Install the packages (needs [uv](https://docs.astral.sh/uv/) and Python 3.11+)
```bash
uv sync
```

### 3. Get the data
Download **Motor Vehicle Collisions: Crashes** from
[NYC Open Data](https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95),
keep only crashes from **2024**, and save the file as:
```
data/raw/nyc-crashes.csv
```

### 4. Run the notebook (creates `data/clean/`)
```bash
uv run jupyter lab
```
Open `nyc_crashes_simple.ipynb` and choose **Run All**. The two maps need an internet connection for the map tiles.

> If `data/clean/` is already in the repo, you can skip steps 3 and 4.

### 5. Start the dashboard
```bash
uv run streamlit run app.py
```
It opens at http://localhost:8501.

---

## 🛠️ Built with

Python, pandas, NumPy, scikit-learn (borough recovery), Plotly, Streamlit, Jupyter, uv.

## ⚠️ Limitations

- No traffic-volume data, so counts are **not** the same as risk per car.
- "Injury rate" means the share of crashes with at least one injured person. Deaths (252 fatal crashes) are too rare for reliable rates, so they are counted, not compared.
- About 25% of crashes have no named cause, and they are not average crashes, so the cause rankings describe the other 75%.
- 7.6% of crashes have no borough and about 8.3% have no usable location.
- Recovered boroughs were tested only on crashes that already had a borough.
- The e-bike finding that a cyclist is hurt in only about 21% of e-bike crashes (vs 80% for bikes) is probably because e-bike riders are logged as "motorists". That is a guess, not tested.

## 📄 Data source and license

Data: [NYC Open Data, NYPD Motor Vehicle Collisions](https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95), published by the City of New York. Check the dataset page for its terms of use.

## Author

**Nourhan Osama**
