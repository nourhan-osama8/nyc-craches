"""Chart functions shared by the notebook and the Streamlit app.

Every function takes already-filtered data and returns a Plotly figure, so the
notebook and the app draw exactly the same chart. Titles are passed in because a
good title states the finding, and the finding depends on the data being shown.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
Z95 = 1.96                      # normal-approximation 95% interval
NYC_CENTER = {"lat": 40.71, "lon": -73.97}


def rate_table(df, by, flag="injured_any", min_n=1):
    """Share of crashes where `flag` is True, per group, with its standard error.

    A rate needs its group size next to it: 40% of 20 crashes is far less certain
    than 40% of 20,000, which is what `se` (and the error bars) express.
    """
    g = df.groupby(by, observed=True)[flag].agg(crashes="size", cases="sum").reset_index()
    g["rate"] = g["cases"] / g["crashes"]
    g["se"] = np.sqrt(g["rate"] * (1 - g["rate"]) / g["crashes"])
    return g[g["crashes"] >= min_n].reset_index(drop=True)


def count_bar(counts, title, xlabel, ylabel="Crashes", horizontal=False, pct=False):
    """Bar chart of a Series (index = categories)."""
    d = counts.rename_axis("cat").reset_index(name="value")
    d["cat"] = d["cat"].astype(str)
    if horizontal:
        d = d.iloc[::-1]
        fig = px.bar(d, x="value", y="cat", orientation="h", title=title,
                     labels={"value": ylabel, "cat": xlabel})
    else:
        fig = px.bar(d, x="cat", y="value", title=title, labels={"value": ylabel, "cat": xlabel})
    fig.update_traces(hovertemplate="%{y}<extra></extra>" if not horizontal else "%{x}<extra></extra>")
    fig.update_layout(showlegend=False)
    if pct:
        (fig.update_xaxes if horizontal else fig.update_yaxes)(ticksuffix="%")
    return fig


def rate_bar(rt, x, title, xlabel, ylabel="Crashes with at least one injury (%)",
             baseline=None, horizontal=False, color=None):
    """Bar chart of a rate_table with 95% error bars and the group size on the bar."""
    d = rt.copy()
    d["pct"] = d["rate"] * 100
    d["err"] = Z95 * d["se"] * 100
    d["n"] = d["crashes"].map("n={:,}".format)
    x = x if isinstance(x, str) else x[0]
    if horizontal:
        d = d.iloc[::-1]
        fig = px.bar(d, x="pct", y=x, error_x="err", orientation="h", text="n", color=color,
                     title=title, labels={"pct": ylabel, x: xlabel}, barmode="group")
        if baseline is not None:
            fig.add_vline(x=baseline * 100, line_dash="dash", annotation_text=f"all crashes: {baseline:.1%}")
    else:
        fig = px.bar(d, x=x, y="pct", error_y="err", text="n", color=color,
                     title=title, labels={"pct": ylabel, x: xlabel}, barmode="group")
        if baseline is not None:
            fig.add_hline(y=baseline * 100, line_dash="dash", annotation_text=f"all crashes: {baseline:.1%}")
    fig.update_traces(textposition="inside")
    return fig


def hour_chart(df, title, flag="injured_any"):
    """Two aligned panels by hour: how many crashes (top) and the injury rate with its 95% band (bottom)."""
    by_hour = df.groupby("hour").size()
    rt = rate_table(df, "hour", flag)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Crashes per hour", "Share of crashes with at least one injury (95% band)"))
    fig.add_bar(x=by_hour.index, y=by_hour.values, name="Crashes", row=1, col=1)
    hi = (rt["rate"] + Z95 * rt["se"]) * 100
    lo = (rt["rate"] - Z95 * rt["se"]) * 100
    fig.add_scatter(x=rt["hour"], y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip", row=2, col=1)
    fig.add_scatter(x=rt["hour"], y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(99,110,250,0.25)", showlegend=False, hoverinfo="skip", row=2, col=1)
    fig.add_scatter(x=rt["hour"], y=rt["rate"] * 100, mode="lines+markers", name="Injury rate", row=2, col=1)
    fig.update_xaxes(title_text="Hour of day (0 = midnight)", dtick=1, row=2, col=1)
    fig.update_yaxes(title_text="Crashes", row=1, col=1)
    fig.update_yaxes(title_text="%", ticksuffix="%", row=2, col=1)
    fig.update_layout(title=title, showlegend=False, height=600)
    return fig


def heatmap(pivot, title, colorbar_title):
    """Weekday (rows) x hour (columns) heat map from a pivot table."""
    fig = px.imshow(pivot, aspect="auto", color_continuous_scale="YlOrRd", title=title,
                    labels=dict(x="Hour of day", y="Weekday", color=colorbar_title))
    fig.update_xaxes(dtick=1)
    return fig


def density_map(df, title, zoom=9.3, radius=5):
    """Heat map of crash locations (needs latitude and longitude, no missing values)."""
    fig = px.density_map(df, lat="latitude", lon="longitude", radius=radius, zoom=zoom,
                         center=NYC_CENTER, map_style="open-street-map", title=title)
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=50, b=0))
    return fig


def point_map(df, title, zoom=9.3, hover=None):
    """One dot per crash (use for rare events, e.g. fatal crashes)."""
    fig = px.scatter_map(df, lat="latitude", lon="longitude", hover_name=hover, zoom=zoom,
                         center=NYC_CENTER, map_style="open-street-map", title=title)
    fig.update_traces(marker=dict(size=8, color="crimson"))
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=50, b=0))
    return fig
