"""
Heart Rate Analysis Over a 24-Hour Period
Analyzes data sampled every 5 minutes (288 data points per day)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from datetime import datetime, timedelta


# ─────────────────────────────────────────────
# 1.  DATA GENERATION (replace with real data)
# ─────────────────────────────────────────────

def generate_sample_data(date: str = "2024-01-15", seed: int = 42) -> pd.DataFrame:
    """
    Generate realistic 24-hour heart rate data sampled every 5 minutes.
    Replace this function with your real data source (CSV, wearable API, etc.).
    """
    np.random.seed(seed)
    start = datetime.strptime(date, "%Y-%m-%d")
    timestamps = [start + timedelta(minutes=5 * i) for i in range(288)]  # 24h × 12/h

    # Simulate realistic circadian HR pattern
    hours = np.linspace(0, 24, 288)
    base_hr = (
        62                                           # resting baseline
        + 8  * np.sin(2 * np.pi * (hours - 14) / 24)  # circadian dip at night
        - 10 * np.exp(-((hours - 2) ** 2) / 6)        # deep-sleep dip ~2 AM
        + 20 * np.exp(-((hours - 9) ** 2) / 2)        # morning rise
        + 25 * np.exp(-((hours - 12) ** 2) / 1.5)     # lunch-hour activity
        + 30 * np.exp(-((hours - 17) ** 2) / 1)       # evening workout
        + np.random.normal(0, 4, 288)                  # natural variability
    )
    base_hr = np.clip(base_hr, 45, 185).astype(int)

    return pd.DataFrame({"timestamp": timestamps, "heart_rate": base_hr})


# ─────────────────────────────────────────────
# 2.  LOADING REAL DATA FROM A CSV
# ─────────────────────────────────────────────

def load_from_csv(filepath: str) -> pd.DataFrame:
    """
    Load heart rate data from a CSV file.

    Expected CSV format:
        timestamp,heart_rate
        2024-01-15 00:00:00,58
        2024-01-15 00:05:00,57
        ...

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with 'timestamp' (datetime) and 'heart_rate' (int) columns.
    """
    df = pd.read_csv(filepath, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# 3.  CORE ANALYSIS
# ─────────────────────────────────────────────

HR_ZONES = {
    "Resting"    : (0,   60,  "#4a90d9"),
    "Light"      : (60,  80,  "#5cb85c"),
    "Moderate"   : (80,  100, "#f0ad4e"),
    "Vigorous"   : (100, 140, "#e67e22"),
    "Peak"       : (140, 999, "#e74c3c"),
}


def classify_zone(hr: int) -> str:
    for zone, (lo, hi, _) in HR_ZONES.items():
        if lo <= hr < hi:
            return zone
    return "Peak"


def compute_stats(df: pd.DataFrame) -> dict:
    hr = df["heart_rate"]
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["zone"] = hr.apply(classify_zone)

    # Hourly aggregates
    hourly = df.groupby("hour")["heart_rate"].agg(["mean", "min", "max", "std"]).round(1)

    # Time-in-zone (minutes, each row = 5 min)
    zone_time = df["zone"].value_counts() * 5  # minutes

    # HRV proxy: RMSSD on consecutive differences
    diffs = np.diff(hr.values)
    rmssd = np.sqrt(np.mean(diffs ** 2))

    # Anomalies: >2 std deviations from mean
    mean, std = hr.mean(), hr.std()
    anomalies = df[(hr < mean - 2 * std) | (hr > mean + 2 * std)]

    return {
        "mean"       : round(hr.mean(), 1),
        "median"     : int(hr.median()),
        "min"        : int(hr.min()),
        "max"        : int(hr.max()),
        "std"        : round(hr.std(), 1),
        "rmssd"      : round(rmssd, 1),
        "zone_time"  : zone_time,
        "hourly"     : hourly,
        "anomalies"  : anomalies,
        "df"         : df,
    }


# ─────────────────────────────────────────────
# 4.  VISUALIZATION
# ─────────────────────────────────────────────

def plot_analysis(stats: dict, title: str = "24-Hour Heart Rate Analysis") -> None:
    df       = stats["df"]
    hourly   = stats["hourly"]
    zone_time = stats["zone_time"]
    anomalies = stats["anomalies"]

    fig = plt.figure(figsize=(18, 14), facecolor="#0d1117")
    fig.suptitle(title, fontsize=22, fontweight="bold", color="white", y=0.98)

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    ax_main  = fig.add_subplot(gs[0, :])   # full-width time series
    ax_hour  = fig.add_subplot(gs[1, :2])  # hourly avg bar chart
    ax_zone  = fig.add_subplot(gs[1, 2])   # zone pie chart
    ax_dist  = fig.add_subplot(gs[2, 0])   # HR distribution
    ax_stats = fig.add_subplot(gs[2, 1])   # summary stats text
    ax_anml  = fig.add_subplot(gs[2, 2])   # anomaly scatter

    DARK_BG  = "#0d1117"
    PANEL_BG = "#161b22"
    TEXT_COL = "#e6edf3"
    GRID_COL = "#21262d"
    HR_COLOR = "#58a6ff"

    for ax in [ax_main, ax_hour, ax_zone, ax_dist, ax_stats, ax_anml]:
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=TEXT_COL, labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_COL)

    # ── 4a. Main time-series ──────────────────
    ax_main.plot(df["timestamp"], df["heart_rate"],
                 color=HR_COLOR, linewidth=0.9, alpha=0.85, label="Heart Rate")
    ax_main.fill_between(df["timestamp"], df["heart_rate"],
                         alpha=0.15, color=HR_COLOR)
    # Zone bands
    for zone, (lo, hi, col) in HR_ZONES.items():
        ax_main.axhspan(lo, min(hi, 190), alpha=0.04, color=col)
    # Anomalies
    if not anomalies.empty:
        ax_main.scatter(anomalies["timestamp"], anomalies["heart_rate"],
                        color="#ff6b6b", s=30, zorder=5, label="Anomaly")
    ax_main.set_xlim(df["timestamp"].iloc[0], df["timestamp"].iloc[-1])
    ax_main.set_ylim(35, 195)
    ax_main.set_ylabel("BPM", color=TEXT_COL, fontsize=10)
    ax_main.set_title("Heart Rate Over Time", color=TEXT_COL, fontsize=12, pad=8)
    ax_main.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    ax_main.grid(color=GRID_COL, linewidth=0.5, alpha=0.6)
    ax_main.legend(facecolor=PANEL_BG, edgecolor=GRID_COL,
                   labelcolor=TEXT_COL, fontsize=9)

    # ── 4b. Hourly averages ───────────────────
    bars = ax_hour.bar(hourly.index, hourly["mean"],
                       color=HR_COLOR, alpha=0.75, width=0.7)
    ax_hour.errorbar(hourly.index, hourly["mean"],
                     yerr=hourly["std"], fmt="none",
                     color="white", alpha=0.4, capsize=3, linewidth=1)
    ax_hour.set_xlabel("Hour of Day", color=TEXT_COL, fontsize=9)
    ax_hour.set_ylabel("Avg BPM",    color=TEXT_COL, fontsize=9)
    ax_hour.set_title("Hourly Average Heart Rate", color=TEXT_COL, fontsize=11, pad=6)
    ax_hour.set_xticks(range(0, 24, 2))
    ax_hour.grid(axis="y", color=GRID_COL, linewidth=0.5, alpha=0.6)

    # ── 4c. Zone pie chart ────────────────────
    zone_labels = [z for z in HR_ZONES if z in zone_time.index]
    zone_vals   = [zone_time.get(z, 0) for z in zone_labels]
    zone_colors = [HR_ZONES[z][2] for z in zone_labels]
    wedges, texts, autotexts = ax_zone.pie(
        zone_vals, labels=zone_labels, colors=zone_colors,
        autopct="%1.0f%%", startangle=90,
        textprops={"color": TEXT_COL, "fontsize": 8},
        wedgeprops={"linewidth": 1.5, "edgecolor": DARK_BG}
    )
    for at in autotexts:
        at.set_fontsize(7)
    ax_zone.set_title("Time in HR Zone (min)", color=TEXT_COL, fontsize=11, pad=6)

    # ── 4d. Distribution histogram ────────────
    ax_dist.hist(df["heart_rate"], bins=30, color=HR_COLOR, alpha=0.8, edgecolor=DARK_BG)
    ax_dist.axvline(stats["mean"], color="#ffa657", linestyle="--",
                    linewidth=1.5, label=f'Mean {stats["mean"]}')
    ax_dist.axvline(stats["median"], color="#3fb950", linestyle="--",
                    linewidth=1.5, label=f'Median {stats["median"]}')
    ax_dist.set_xlabel("BPM", color=TEXT_COL, fontsize=9)
    ax_dist.set_ylabel("Frequency", color=TEXT_COL, fontsize=9)
    ax_dist.set_title("HR Distribution", color=TEXT_COL, fontsize=11, pad=6)
    ax_dist.legend(facecolor=PANEL_BG, edgecolor=GRID_COL,
                   labelcolor=TEXT_COL, fontsize=8)
    ax_dist.grid(color=GRID_COL, linewidth=0.5, alpha=0.6)

    # ── 4e. Summary stats box ─────────────────
    ax_stats.axis("off")
    summary = (
        f"  SUMMARY STATISTICS\n"
        f"  {'─'*22}\n"
        f"  Mean HR      :  {stats['mean']} bpm\n"
        f"  Median HR    :  {stats['median']} bpm\n"
        f"  Min HR       :  {stats['min']} bpm\n"
        f"  Max HR       :  {stats['max']} bpm\n"
        f"  Std Dev      :  {stats['std']} bpm\n"
        f"  RMSSD (HRV)  :  {stats['rmssd']} ms\n"
        f"  Anomalies    :  {len(anomalies)} points\n"
        f"  Data Points  :  {len(df)}\n"
        f"  Interval     :  5 minutes\n"
    )
    ax_stats.text(0.05, 0.95, summary, transform=ax_stats.transAxes,
                  fontsize=10, verticalalignment="top",
                  fontfamily="monospace", color=TEXT_COL,
                  bbox=dict(boxstyle="round,pad=0.5",
                            facecolor="#1c2128", edgecolor=GRID_COL))

    # ── 4f. Anomaly scatter ───────────────────
    ax_anml.scatter(df["timestamp"], df["heart_rate"],
                    c=HR_COLOR, s=4, alpha=0.4, label="Normal")
    if not anomalies.empty:
        ax_anml.scatter(anomalies["timestamp"], anomalies["heart_rate"],
                        c="#ff6b6b", s=30, zorder=5, label=f"Anomaly ({len(anomalies)})")
    mean, std = stats["mean"], stats["std"]
    ax_anml.axhline(mean + 2 * std, color="#ff6b6b", linestyle="--",
                    linewidth=1, alpha=0.7, label="+2σ")
    ax_anml.axhline(mean - 2 * std, color="#ff6b6b", linestyle="--",
                    linewidth=1, alpha=0.7, label="-2σ")
    ax_anml.set_title("Anomaly Detection (±2σ)", color=TEXT_COL, fontsize=11, pad=6)
    ax_anml.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    ax_anml.tick_params(axis="x", rotation=30)
    ax_anml.legend(facecolor=PANEL_BG, edgecolor=GRID_COL,
                   labelcolor=TEXT_COL, fontsize=8)
    ax_anml.grid(color=GRID_COL, linewidth=0.5, alpha=0.6)

    plt.savefig("heart_rate_analysis.png", dpi=150, bbox_inches="tight",
                facecolor=DARK_BG)
    print("✅  Chart saved → heart_rate_analysis.png")
    plt.show()


# ─────────────────────────────────────────────
# 5.  TEXT REPORT
# ─────────────────────────────────────────────

def print_report(stats: dict) -> None:
    z = stats["zone_time"]
    print("\n" + "=" * 50)
    print("   24-HOUR HEART RATE ANALYSIS REPORT")
    print("=" * 50)
    print(f"  Mean HR        : {stats['mean']} bpm")
    print(f"  Median HR      : {stats['median']} bpm")
    print(f"  Min HR         : {stats['min']} bpm")
    print(f"  Max HR         : {stats['max']} bpm")
    print(f"  Std Deviation  : {stats['std']} bpm")
    print(f"  RMSSD (HRV)    : {stats['rmssd']} ms")
    print(f"  Anomalies      : {len(stats['anomalies'])} data points")
    print("\n  Time in HR Zones:")
    for zone in HR_ZONES:
        mins = z.get(zone, 0)
        pct  = mins / (24 * 60) * 100
        bar  = "█" * int(pct / 2)
        print(f"    {zone:<12}: {mins:>4} min  ({pct:>4.1f}%)  {bar}")
    print("\n  Hourly Averages (mean ± std):")
    for hour, row in stats["hourly"].iterrows():
        label = f"{hour:02d}:00"
        print(f"    {label}  →  {row['mean']:>5.1f} ± {row['std']:>4.1f} bpm"
              f"   [min: {row['min']}, max: {row['max']}]")
    print("=" * 50)


# ─────────────────────────────────────────────
# 6.  MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # ── Option A: use generated sample data (default) ──
    df = generate_sample_data(date="2024-01-15")

    # ── Option B: load from your own CSV ──
    # df = load_from_csv("my_heart_rate_data.csv")

    stats = compute_stats(df)
    print_report(stats)
    plot_analysis(stats, title="24-Hour Heart Rate Analysis — Jan 15, 2024")
