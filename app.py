"""NYC Motor Vehicle Crashes 2024: interactive Streamlit dashboard.

Run:  streamlit run app.py
Reads the three files written by the notebook (data/clean/*.parquet) and draws every
chart with the functions in charts.py, so the app and the notebook always agree.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from charts import WEEK, rate_table, count_bar, rate_bar, hour_chart, heatmap, density_map, point_map

CLEAN_DIR = "data/clean"
MAP_POINT_LIMIT = 50_000          # keep the maps fast; a random sample is plenty to show the shape

st.set_page_config(page_title="NYC Crashes 2024", page_icon="🚨", layout="wide")

# ------------------------------------------------------------------ look and feel
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; max-width: 1400px;}
.hero {padding: 1.6rem 2rem; border-radius: 18px; color: #fff; margin-bottom: 1.1rem;
       background: linear-gradient(120deg, #1b2559 0%, #5b2a86 55%, #c2185b 100%);}
.hero h1 {margin: 0; font-size: 2.1rem; color: #fff;}
.hero p {margin: .35rem 0 0; opacity: .92; font-size: 1.02rem;}
[data-testid="stMetric"] {background: rgba(120,120,160,.12); border: 1px solid rgba(120,120,160,.25);
                          padding: 14px 16px; border-radius: 14px;}
.card {background: rgba(120,120,160,.10); border: 1px solid rgba(120,120,160,.25); border-left: 5px solid #c2185b;
       border-radius: 12px; padding: 14px 16px; height: 100%;}
.card .kicker {font-size: .72rem; letter-spacing: .12em; font-weight: 700; color: #c2185b; text-transform: uppercase;}
.card .body {font-size: 1.0rem; margin-top: .3rem; line-height: 1.35;}
.note {opacity: .75; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)


def show(fig):
    """Draw a Plotly figure full width (works on old and new Streamlit versions)."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def card(kicker, body):
    st.markdown(f'<div class="card"><div class="kicker">{kicker}</div><div class="body">{body}</div></div>',
                unsafe_allow_html=True)


def hh(hour):
    return f"{int(hour):02d}:00"


def hour_ranges(hours):
    """[14,15,16,19] -> '14:00 to 16:59, 19:00 to 19:59'"""
    hours, out = sorted(hours), []
    for h in hours:
        if out and h == out[-1][1] + 1:
            out[-1][1] = h
        else:
            out.append([h, h])
    return ", ".join(f"{hh(a)} to {int(b):02d}:59" for a, b in out)


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading cleaned data...")
def load():
    crashes = pd.read_parquet(f"{CLEAN_DIR}/crashes_clean.parquet")
    causes = pd.read_parquet(f"{CLEAN_DIR}/causes_long.parquet")
    vehicles = pd.read_parquet(f"{CLEAN_DIR}/vehicles_long.parquet")
    crashes["weekday"] = pd.Categorical(crashes["weekday"], categories=WEEK, ordered=True)
    crashes["date"] = crashes["crash_datetime"].dt.normalize()
    return crashes, causes, vehicles


try:
    crashes, causes_long, vehicles_long = load()
except FileNotFoundError:
    st.error(f"Cleaned files not found in `{CLEAN_DIR}/`. Run the notebook first (it saves them in its last cleaning step).")
    st.stop()

# ------------------------------------------------------------------ sidebar filters
st.sidebar.title("🎛️ Filters")
dmin, dmax = crashes["date"].min().date(), crashes["date"].max().date()
picked = st.sidebar.date_input("Dates", value=(dmin, dmax), min_value=dmin, max_value=dmax)
if len(picked) != 2:
    st.info("Pick an end date to apply the date filter.")
    st.stop()
d0, d1 = pd.Timestamp(picked[0]), pd.Timestamp(picked[1])

boroughs = ["BRONX", "BROOKLYN", "MANHATTAN", "QUEENS", "STATEN ISLAND", "Unknown"]
chosen = st.sidebar.multiselect("Boroughs", boroughs, default=boroughs)
hours = st.sidebar.slider("Hours of the day", 0, 23, (0, 23))
use_inferred = st.sidebar.toggle("Include boroughs recovered from coordinates", value=True,
                                 help="28% of crashes had no borough. We recovered most from their coordinates; turn this off to use only police-reported boroughs.")
drop_midnight = st.sidebar.toggle("Exclude suspicious 00:00 times", value=False,
                                  help="1,600+ crashes are logged at exactly 00:00, probably a default. Turn this on to see hour charts without them.")

mask = (crashes["date"].between(d0, d1) & crashes["borough"].isin(chosen) & crashes["hour"].between(*hours))
if not use_inferred:
    mask &= crashes["borough_source"] != "inferred"
if drop_midnight:
    mask &= ~crashes["time_is_midnight"]
f = crashes[mask]

if f.empty:
    st.warning("No crashes match these filters. Widen them in the sidebar.")
    st.stop()

N = len(f)
BASE = f["injured_any"].mean()                      # injury rate of the current selection
BASE_YEAR = crashes["injured_any"].mean()           # injury rate of the whole year
all_days = pd.Series(pd.date_range(d0, d1))         # every calendar day in the selected range
st.sidebar.caption(f"**{N:,}** of {len(crashes):,} crashes selected")

# ------------------------------------------------------------------ header and KPIs
st.markdown(f"""
<div class="hero">
  <h1>🚨 NYC Motor Vehicle Crashes 2024</h1>
  <p>When and where do crashes happen, why, and who gets hurt? Every chart reacts to the filters on the left.</p>
</div>
""", unsafe_allow_html=True)

k = st.columns(5)
k[0].metric("Crashes", f"{N:,}")
k[1].metric("Crashes with an injury", f"{BASE:.1%}", f"{(BASE - BASE_YEAR) * 100:+.1f} pts vs full year", delta_color="inverse")
k[2].metric("People injured", f"{int(f['number_of_persons_injured'].sum()):,}")
k[3].metric("People killed", f"{int(f['number_of_persons_killed'].sum()):,}")
k[4].metric("Fatal crashes", f"{int(f['killed_any'].sum()):,}")

# ------------------------------------------------------------------ shared calculations
by_hour = f.groupby("hour").size()
rt_hour = rate_table(f, "hour")
rt_hour_ok = rt_hour[rt_hour["crashes"] >= 100]
if rt_hour_ok.empty:
    rt_hour_ok = rt_hour
busiest = int(by_hour.idxmax())
riskiest = rt_hour_ok.loc[rt_hour_ok["rate"].idxmax()]

known = f[f["borough"] != "Unknown"]
rt_borough = rate_table(known, "borough").sort_values("rate", ascending=False) if len(known) else pd.DataFrame()

named = causes_long[causes_long["collision_id"].isin(f["collision_id"])].merge(
    f[["collision_id", "injured_any", "killed_any"]], on="collision_id")


def road_users(d):
    rows = {}
    for label, col in [("Pedestrians", "pedestrians"), ("Cyclists", "cyclist"), ("Motorists", "motorist")]:
        rows[label] = [d[f"number_of_{col}_injured"].sum(), d[f"number_of_{col}_killed"].sum()]
    u = pd.DataFrame(rows, index=["injured", "killed"]).T
    u.loc["Other"] = [d["number_of_persons_injured"].sum() - u["injured"].sum(),
                      d["number_of_persons_killed"].sum() - u["killed"].sum()]
    u["harmed"] = u["injured"] + u["killed"]
    u["died_pct"] = np.where(u["harmed"] > 0, u["killed"] / u["harmed"] * 100, np.nan)
    return u


users = road_users(f)

# ------------------------------------------------------------------ tabs
tab_over, tab_when, tab_where, tab_why, tab_who, tab_q8, tab_data = st.tabs(
    ["🏠 Overview", "🕒 When", "📍 Where", "⚠️ Why", "🧍 Who", "🔬 Inside boroughs", "🧹 Data & method"])

# ============ OVERVIEW
with tab_over:
    st.subheader("Headline findings for this selection")
    c = st.columns(4)
    with c[0]:
        card("When", f"Most crashes happen at <b>{hh(busiest)}</b>, but the highest injury rate is at "
                     f"<b>{hh(riskiest['hour'])}</b> ({riskiest['rate']:.0%} vs {BASE:.0%} overall). Busiest is not the same as most dangerous.")
    with c[1]:
        if len(rt_borough):
            top_b, most_b = rt_borough.iloc[0], rt_borough.sort_values("crashes", ascending=False).iloc[0]
            card("Where", f"<b>{top_b['borough'].title()}</b> has the highest injury rate ({top_b['rate']:.1%}); "
                          f"<b>{most_b['borough'].title()}</b> has the most crashes ({int(most_b['crashes']):,}).")
        else:
            card("Where", "No crashes with a known borough in this selection.")
    with c[2]:
        rc = rate_table(named[named["cause"].notna()], "cause", min_n=100).sort_values("rate", ascending=False) if len(named) else pd.DataFrame()
        if len(rc):
            card("Why", f"<b>{rc.iloc[0]['cause']}</b> injures <b>{rc.iloc[0]['rate']:.0%}</b> of the crashes it appears in, "
                        f"against {BASE:.0%} for all crashes.")
        else:
            card("Why", "Not enough crashes with a named cause in this selection.")
    with c[3]:
        ped, mot = users.loc["Pedestrians", "died_pct"], users.loc["Motorists", "died_pct"]
        if pd.notna(ped) and pd.notna(mot) and mot > 0:
            card("Who", f"A harmed pedestrian is <b>{ped / mot:.1f}x</b> as likely to die as a harmed motorist "
                        f"({ped:.2f}% vs {mot:.2f}%), even though motorists are hurt far more often.")
        else:
            card("Who", "Not enough deaths in this selection to compare road users.")

    st.write("")
    show(hour_chart(f, f"Crashes peak at {hh(busiest)}; the injury rate peaks at {hh(riskiest['hour'])}"))
    st.caption("Top: how many crashes. Bottom: the share that injure someone, with a 95% band (a wide band means few crashes, so be careful).")

# ============ WHEN
with tab_when:
    st.subheader("When do crashes happen?")
    days_per_weekday = all_days.dt.day_name().value_counts().reindex(WEEK).replace(0, np.nan)
    per_weekday = (f.groupby("weekday", observed=True).size().reindex(WEEK, fill_value=0) / days_per_weekday).round(1)
    days_per_month = all_days.dt.month.value_counts().sort_index()
    per_month = (f.groupby("month").size() / days_per_month).dropna().round(1)

    a, b = st.columns(2)
    with a:
        if per_weekday.notna().any():
            show(count_bar(per_weekday, f"{per_weekday.idxmax()} is the busiest day ({per_weekday.max():.0f} crashes per day)",
                           "Weekday", "Crashes per day"))
    with b:
        show(count_bar(per_month, f"Month changes little: {per_month.min():.0f} to {per_month.max():.0f} crashes per day",
                       "Month (1 = January)", "Crashes per day"))
    st.caption("Per **calendar day**, not raw counts: a weekday occurs a different number of times in the range, and months have different lengths.")

    per_day = f.pivot_table(index="weekday", columns="hour", values="collision_id", aggfunc="size", observed=True)
    per_day = per_day.reindex(WEEK).div(days_per_weekday, axis=0).round(1)
    rate_grid = rate_table(f, ["weekday", "hour"], min_n=30)
    rate_grid = rate_grid.pivot(index="weekday", columns="hour", values="rate").reindex(WEEK) * 100

    a, b = st.columns(2)
    with a:
        st.markdown("**Busiest slots**")
        show(heatmap(per_day, "Average crashes per day, by weekday and hour", "Crashes/day"))
    with b:
        st.markdown("**Most injurious slots**")
        show(heatmap(rate_grid.round(1), "Injury rate (%) by weekday and hour", "Injury %"))
    st.caption("Injury-rate cells with fewer than 30 crashes are left blank because their rate would be too uncertain.")

# ============ WHERE
with tab_where:
    st.subheader("Where do crashes happen?")
    if len(rt_borough):
        a, b = st.columns([3, 2])
        with a:
            top_b = rt_borough.iloc[0]
            show(rate_bar(rt_borough, "borough", f"{top_b['borough'].title()} has the highest injury rate ({top_b['rate']:.1%})",
                          "Borough", baseline=BASE))
        with b:
            fb = known.groupby("borough")["killed_any"].sum()
            tab = rt_borough.set_index("borough")[["crashes", "rate"]].join(fb.rename("fatal_crashes"))
            tab["fatal per 1,000"] = (tab["fatal_crashes"] / tab["crashes"] * 1000).round(1)
            tab["rate"] = (tab["rate"] * 100).round(1)
            st.dataframe(tab.rename(columns={"rate": "injury rate %"}), width="stretch")
            st.caption("The `Unknown` borough is left out of this comparison.")
    else:
        st.info("No crashes with a known borough in this selection.")

    st.markdown("#### Streets with the most crashes")
    s1, s2 = st.columns([1, 3])
    top_n = s1.slider("How many streets", 5, 30, 12)
    only_on_street = s1.checkbox("Only crashes on the roadway", value=False,
                                 help="Crashes recorded at an address (a building or parking lot) are left out.")
    sd = f[f["street_source"] == "on street"] if only_on_street else f
    streets = (sd.groupby(["borough", "street"]).agg(crashes=("injured_any", "size"), injury_rate=("injured_any", "mean"),
                                                     fatal=("killed_any", "sum"))
               .nlargest(top_n, "crashes").reset_index())
    streets["injury_rate"] = (streets["injury_rate"] * 100).round(1)
    with s2:
        st.dataframe(streets, hide_index=True, width="stretch",
                     column_config={"crashes": st.column_config.ProgressColumn("crashes", min_value=0, max_value=int(streets["crashes"].max()), format="%d"),
                                    "injury_rate": st.column_config.NumberColumn("injury rate %", format="%.1f")})
    st.caption("Highways and parkways dominate because they carry the most cars. This is a result about **counts**; the data has no traffic volume, so it cannot say which road is more dangerous per car.")

    st.markdown("#### Map")
    geo = f[f["has_location"]]
    if geo.empty:
        st.info("No crashes with a valid location in this selection.")
    else:
        view = st.radio("Show", ["Crash density", "Fatal crashes only"], horizontal=True)
        if view == "Crash density":
            sample = geo.sample(MAP_POINT_LIMIT, random_state=0) if len(geo) > MAP_POINT_LIMIT else geo
            show(density_map(sample, f"{len(geo):,} crashes with a valid location"))
        else:
            fatal = geo[geo["killed_any"]]
            if fatal.empty:
                st.info("No fatal crashes with a location in this selection.")
            else:
                show(point_map(fatal, f"{len(fatal):,} fatal crashes (hover for the street)", hover="street"))

        st.markdown("#### The 10 busiest spots (~100 m grid cells)")
        cells = geo.assign(lat=geo["latitude"].round(3), lon=geo["longitude"].round(3))
        spots = (cells.groupby(["lat", "lon"]).agg(crashes=("street", "size"),
                                                   street=("street", lambda s: s.mode().iat[0]),       # most common street in the cell
                                                   borough=("borough", lambda s: s.mode().iat[0]),
                                                   injury_rate=("injured_any", "mean"))
                 .nlargest(10, "crashes").reset_index())
        spots["injury_rate"] = (spots["injury_rate"] * 100).round(1)
        st.dataframe(spots, hide_index=True, width="stretch")

# ============ WHY
with tab_why:
    st.subheader("Why do crashes happen?")
    st.caption("Built from **all five** vehicle slots, one count per crash and cause. Only named causes are ranked: 'Unspecified' is not a cause.")
    min_n = st.slider("Minimum crashes for a cause to be ranked by injury rate", 30, 500, 200, step=10,
                      help="A rate from a handful of crashes is too uncertain to rank.")
    if named.empty:
        st.info("No named causes in this selection.")
    else:
        by_cause = named.groupby("cause").size().nlargest(12) / N * 100
        rc = rate_table(named, "cause", min_n=min_n).sort_values("rate", ascending=False).head(12)
        a, b = st.columns(2)
        with a:
            show(count_bar(by_cause.round(1), f"Most common: {by_cause.index[0]}", "Cause", "% of all crashes",
                           horizontal=True, pct=True).update_layout(height=560))
        with b:
            if rc.empty:
                st.info("No cause reaches that many crashes. Lower the minimum.")
            else:
                show(rate_bar(rc, "cause", f"Most injurious: {rc.iloc[0]['cause']} ({rc.iloc[0]['rate']:.0%})", "Cause",
                              baseline=BASE, horizontal=True).update_layout(height=560))
        st.markdown(f"**{named['collision_id'].nunique() / N:.0%}** of the selected crashes have at least one named cause, "
                    "so these charts describe that part of the data only. Crashes with no named cause are *not* average crashes "
                    "(blank causes are mostly pedestrian crashes), so treat the ranking as a guide, not a full picture.")

# ============ WHO
with tab_who:
    st.subheader("Who gets hurt?")
    a, b = st.columns(2)
    with a:
        show(count_bar(users["injured"], f"Motorists are hurt most often ({int(users.loc['Motorists', 'injured']):,} people)",
                       "Road user", "People injured"))
    with b:
        dp = users["died_pct"].round(2)
        show(count_bar(dp, "Pedestrians are the most likely to die once harmed", "Road user", "% of harmed people who died", pct=True))
    st.caption("'Other' = people counted in the crash total but not as pedestrian, cyclist or motorist.")

    st.markdown("#### Bikes, e-bikes and motorcycles")
    none_of_three = ~(f["involves_bicycle"] | f["involves_ebike"] | f["involves_motorcycle"])
    involving = {"Bicycle": f["involves_bicycle"], "E-bike / e-scooter": f["involves_ebike"],
                 "Motorcycle / moped / scooter": f["involves_motorcycle"], "None of these three": none_of_three}
    parts = [f[m].assign(group=name) for name, m in involving.items() if m.any()]
    rv = rate_table(pd.concat(parts), "group").sort_values("rate", ascending=False)
    ref = rv.loc[rv["group"] == "None of these three", "rate"]
    ref_txt = f" vs {ref.iloc[0]:.0%} for the rest" if len(ref) else ""
    a, b = st.columns([3, 2])
    with a:
        show(rate_bar(rv, "group", f"{rv.iloc[0]['group']} crashes injure {rv.iloc[0]['rate']:.0%}{ref_txt}", "Crash involves", baseline=BASE))
    with b:
        fat = pd.concat(parts).groupby("group")["killed_any"].agg(fatal="sum", n="size")
        fat["fatal per 1,000"] = (fat["fatal"] / fat["n"] * 1000).round(1)
        st.dataframe(fat[["fatal", "fatal per 1,000"]].sort_values("fatal per 1,000", ascending=False), width="stretch")
        st.caption("Deaths are rare, so the per-1,000 numbers move a lot with small groups.")

    st.markdown("#### Vehicle groups involved")
    vl = vehicles_long[vehicles_long["collision_id"].isin(f["collision_id"])]
    share = (vl.groupby("vehicle_group").size() / N * 100).sort_values(ascending=False).round(1)
    show(count_bar(share, "% of crashes involving each vehicle group", "Vehicle group", "% of crashes",
                   horizontal=True, pct=True).update_layout(height=450))

# ============ Q8: inside boroughs
with tab_q8:
    st.subheader("Does the high-risk-hours pattern hold inside every borough?")
    st.markdown("A pattern in the whole city can hide the fact that **one borough drives it** (Simpson's paradox). "
                "Step 1: an hour is *high risk* if its injury rate is above average by more than 2 standard errors, so chance alone is unlikely to explain it. "
                "Step 2: compare the injury rate inside and outside those hours **within each borough**.")
    hot = rt_hour.loc[(rt_hour["rate"] - BASE) > 2 * rt_hour["se"], "hour"].tolist()
    if not hot:
        st.info("No hour is clearly above average in this selection, so there is no high-risk window to test. Widen the filters.")
    else:
        st.success(f"High-risk hours in this selection: **{hour_ranges(hot)}**")
        w = known.assign(window=np.where(known["hour"].isin(hot), "high-risk hours", "other hours"))
        inside = rate_table(w, ["borough", "window"])
        wide = inside.pivot(index="borough", columns="window", values="rate")
        if wide.shape[1] < 2:
            st.info("Every selected hour is high risk (or none is), so there is nothing to compare. Change the hour filter.")
        else:
            gap = ((wide["high-risk hours"] - wide["other hours"]) * 100).dropna()
            holds = int((gap > 0).sum())
            show(rate_bar(inside, "borough", f"The gap points the same way in {holds} of {len(gap)} boroughs",
                          "Borough", baseline=BASE, color="window"))
            g = gap.round(1).rename("gap (points)").to_frame()
            g["verdict"] = np.where(g["gap (points)"] > 0, "higher in high-risk hours", "NOT higher")
            st.dataframe(g, width="stretch")
            if holds == len(gap):
                st.markdown("✅ **The pattern is general:** no single borough drives it.")
            else:
                st.markdown("⚠️ **The pattern does not hold everywhere.** Look at the boroughs marked NOT higher.")

            if use_inferred:
                st.caption("Tip: switch off 'Include boroughs recovered from coordinates' in the sidebar to re-run this with police-reported boroughs only.")

# ============ DATA & METHOD
with tab_data:
    st.subheader("How the data was cleaned, and how much to trust it")
    q = st.columns(4)
    q[0].metric("Valid location", f"{f['has_location'].mean():.1%}")
    q[1].metric("Borough from police", f"{(f['borough_source'] == 'reported').mean():.1%}")
    q[2].metric("Has a named cause", f"{f['cause_known'].mean():.1%}")
    q[3].metric("Time logged as 00:00", f"{f['time_is_midnight'].mean():.1%}")

    a, b = st.columns(2)
    with a:
        show(count_bar(f["borough_source"].value_counts(), "Where each crash's borough came from", "Source", "Crashes"))
    with b:
        status = pd.Series(np.where(f["cause_known"], "Named cause", f["cause_1"]))
        show(count_bar(status.value_counts(), "What we know about the first vehicle's cause", "Cause status", "Crashes"))

    st.markdown("""
**Cleaning rules (one line each)**
- Nothing is deleted: every crash stays; problems are **flagged**, not removed.
- Dates and times merge into one datetime. Hours are used, never minutes (times are rounded).
- Impossible coordinates (0, outside NYC) become missing; the rest of the crash is kept.
- A missing borough is recovered from coordinates only when all 5 nearest neighbours agree (about 99.9% accurate when tested). Otherwise `Unknown`.
- Street comes from `on_street_name`, or from the address when that is empty.
- Blank, "Unspecified" and named causes are kept apart because they describe different kinds of crashes.
- 655 free-text vehicle spellings are mapped to 11 groups with simple keyword rules.

**Limits to keep in mind**
- No traffic-volume data, so counts show where crashes are recorded, not which place is riskier per car.
- Injury rate = share of crashes with at least one injured person. Deaths are too rare for reliable rates.
- Recovered boroughs were tested only on crashes that already had one.
""")

    with st.expander("Download the selected crashes"):
        if st.checkbox("Prepare CSV"):
            st.download_button("Download CSV", f.drop(columns=["date"]).to_csv(index=False).encode("utf-8"),
                               file_name="nyc_crashes_selection.csv", mime="text/csv")

st.caption("Data: NYC Open Data, NYPD motor-vehicle collisions 2024. Built with Streamlit and Plotly.")