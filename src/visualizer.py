"""Matplotlib visualization suite for COVID-19 trends, ML forecasts, and patient analysis."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import OUTPUT_FIGURES_DIR, ensure_directories

logger = logging.getLogger(__name__)

# Consistent, high-contrast visual palette
PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#E05A47",
    "amber": "#E69F00",
    "purple": "#6A4C93",
    "green": "#2A9D8F",
    "slate": "#5C6B73",
    "light_bg": "#F8FAFC",
}


def _configure_style() -> None:
    """Set clean global Matplotlib typography and grid aesthetics."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": PALETTE["light_bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.alpha": 0.55,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def plot_global_trends(clean_ts: pd.DataFrame, save_dir: Path = OUTPUT_FIGURES_DIR) -> Path:
    """Create 2x2 figure of global & country-level COVID-19 epidemiological trends."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "COVID-19 Tracer: Epidemiological Trends Overview (2024 - 2025)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    global_daily = (
        clean_ts.groupby("date", as_index=False)[
            ["confirmed", "deaths", "recovered", "active", "new_cases", "new_deaths"]
        ]
        .sum()
        .sort_values("date")
    )
    dates = pd.to_datetime(global_daily["date"])
    cases_ma7 = global_daily["new_cases"].rolling(7, min_periods=1).mean()
    deaths_ma7 = global_daily["new_deaths"].rolling(7, min_periods=1).mean()

    # 1. Global Daily Cases
    ax = axes[0, 0]
    ax.plot(dates, global_daily["new_cases"], color="#93C5FD", alpha=0.65, lw=1.0, label="Daily New Cases")
    ax.plot(dates, cases_ma7, color=PALETTE["navy"], lw=2.2, label="7-Day Moving Avg")
    peak_idx = int(global_daily["new_cases"].idxmax())
    ax.scatter([dates.iloc[peak_idx]], [global_daily["new_cases"].iloc[peak_idx]], color=PALETTE["coral"], zorder=5)
    ax.annotate(
        f"Peak: {int(global_daily['new_cases'].iloc[peak_idx]):,}",
        xy=(dates.iloc[peak_idx], global_daily["new_cases"].iloc[peak_idx]),
        xytext=(12, -16),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color=PALETTE["coral"],
    )
    ax.set_title("Global Daily New Cases & 7-Day Moving Average")
    ax.set_ylabel("Daily Cases")
    ax.legend(loc="upper right")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    # 2. Global Daily Deaths
    ax = axes[0, 1]
    ax.plot(dates, global_daily["new_deaths"], color="#FCA5A5", alpha=0.65, lw=1.0, label="Daily New Deaths")
    ax.plot(dates, deaths_ma7, color=PALETTE["coral"], lw=2.2, label="7-Day Moving Avg")
    ax.set_title("Global Daily New Deaths & 7-Day Moving Average")
    ax.set_ylabel("Daily Deaths")
    ax.legend(loc="upper right")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    # 3. Country-wise 7-day MA Comparison
    ax = axes[1, 0]
    colors = [
        PALETTE["navy"],
        PALETTE["coral"],
        PALETTE["teal"],
        PALETTE["amber"],
        PALETTE["purple"],
        PALETTE["green"],
    ]
    for idx, (country, grp) in enumerate(clean_ts.groupby("country")):
        grp_sorted = grp.sort_values("date")
        ax.plot(
            pd.to_datetime(grp_sorted["date"]),
            grp_sorted["cases_7d_ma"],
            label=country,
            color=colors[idx % len(colors)],
            lw=1.7,
        )
    ax.set_title("Country-Wise Daily Cases (7-Day Moving Average)")
    ax.set_ylabel("Cases (7d MA)")
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    # 4. Cumulative Confirmed vs Recovered vs Active
    ax = axes[1, 1]
    ax.plot(dates, global_daily["confirmed"] / 1e6, color=PALETTE["navy"], lw=2.2, label="Confirmed (M)")
    ax.plot(dates, global_daily["recovered"] / 1e6, color=PALETTE["green"], lw=2.2, label="Recovered (M)")
    ax.plot(dates, global_daily["active"] / 1e6, color=PALETTE["amber"], lw=2.0, linestyle="--", label="Active (M)")
    ax.set_title("Cumulative Confirmed, Recovered & Active Cases")
    ax.set_ylabel("Population (Millions)")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = save_dir / "01_covid_trends_overview.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_country_and_eda_summary(
    clean_ts: pd.DataFrame,
    eda_summary: Dict[str, Any],
    save_dir: Path = OUTPUT_FIGURES_DIR,
) -> Path:
    """Create 2x2 figure of country metrics, feature correlations, and symptom prevalence."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "COVID-19 Tracer: Country Benchmarks, Correlations & Patient Symptom Profile",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    country_stats = eda_summary["timeseries_eda"]["country_summary"]
    countries = sorted(country_stats.keys(), key=lambda c: country_stats[c]["total_confirmed"])
    confirmed_m = [country_stats[c]["total_confirmed"] / 1e6 for c in countries]
    cfr_vals = [country_stats[c]["case_fatality_rate_pct"] for c in countries]
    vax_vals = [country_stats[c]["latest_vaccination_pct"] for c in countries]

    # 1. Total Confirmed by Country
    ax = axes[0, 0]
    bars = ax.barh(countries, confirmed_m, color=PALETTE["teal"], edgecolor="white")
    ax.set_title("Total Confirmed Cases by Country (Millions)")
    ax.set_xlabel("Confirmed Cases (Millions)")
    for bar, val in zip(bars, confirmed_m):
        ax.text(val + 0.05, bar.get_y() + bar.get_height() / 2, f"{val:.2f}M", va="center", fontsize=9)
    ax.set_xlim(0, max(confirmed_m) * 1.18)

    # 2. CFR vs Vaccination Rate
    ax = axes[0, 1]
    x = np.arange(len(countries))
    width = 0.38
    ax2 = ax.twinx()
    b1 = ax.bar(x - width / 2, cfr_vals, width, color=PALETTE["coral"], label="CFR (%)")
    b2 = ax2.bar(x + width / 2, vax_vals, width, color=PALETTE["navy"], alpha=0.85, label="Vaccination (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(countries, rotation=20, ha="right")
    ax.set_ylabel("Case Fatality Rate (%)", color=PALETTE["coral"])
    ax2.set_ylabel("Vaccination Rate (%)", color=PALETTE["navy"])
    ax.set_ylim(0, max(cfr_vals) * 1.28)
    ax2.set_ylim(0, 115)
    ax2.grid(False)
    ax.set_title("Case Fatality Rate vs. Vaccination Coverage")
    lines = [b1, b2]
    labels = ["CFR (%)", "Vaccination (%)"]
    ax.legend(lines, labels, loc="upper left", ncol=2)

    # 3. Epidemiological Correlation Heatmap
    ax = axes[1, 0]
    corr_cols = [
        "new_cases",
        "new_deaths",
        "cases_7d_ma",
        "testing_rate_per_1k",
        "vaccination_rate_pct",
    ]
    short_labels = ["New Cases", "New Deaths", "7d MA", "Testing/1k", "Vax (%)"]
    corr_mat = clean_ts[corr_cols].corr().to_numpy()
    im = ax.imshow(corr_mat, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(len(short_labels)))
    ax.set_yticks(np.arange(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=25, ha="right")
    ax.set_yticklabels(short_labels)
    ax.grid(False)
    for i in range(len(short_labels)):
        for j in range(len(short_labels)):
            val = corr_mat[i, j]
            txt_color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")
    ax.set_title("Epidemiological Feature Correlation Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 4. Symptom Prevalence in COVID+ vs COVID- Patients
    ax = axes[1, 1]
    sym_data = eda_summary["patient_eda"]["symptom_prevalence_pct"]
    sym_names = [s.replace("_", " ").title() for s in sym_data.keys()]
    pos_pcts = [v["positive_pct"] for v in sym_data.values()]
    neg_pcts = [v["negative_pct"] for v in sym_data.values()]
    sx = np.arange(len(sym_names))
    ax.bar(sx - 0.19, pos_pcts, 0.38, color=PALETTE["coral"], label="COVID-19 Positive")
    ax.bar(sx + 0.19, neg_pcts, 0.38, color=PALETTE["slate"], label="COVID-19 Negative")
    ax.set_xticks(sx)
    ax.set_xticklabels(sym_names, rotation=18, ha="right")
    ax.set_ylabel("Prevalence (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Clinical Symptom Prevalence: Positive vs. Negative Patients")
    ax.legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = save_dir / "02_country_comparison_and_correlations.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_forecasting_results(
    forecast_results: Dict[str, Any],
    save_dir: Path = OUTPUT_FIGURES_DIR,
) -> Path:
    """Create 2x2 figure comparing Linear Regression, Random Forest, and LSTM forecasts."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    country = forecast_results["country"]
    fig.suptitle(
        f"COVID-19 Tracer: ML Forecasting Comparison ({country}) — Linear Regression, Random Forest & LSTM",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    test_dates = pd.to_datetime(forecast_results["test_dates"])
    y_test = forecast_results["y_test"]
    preds = forecast_results["test_predictions"]

    # 1. Held-out Test Predictions
    ax = axes[0, 0]
    ax.plot(test_dates, y_test, color="black", lw=2.0, label="Actual Cases")
    ax.plot(test_dates, preds["Linear Regression"], color=PALETTE["amber"], lw=1.5, linestyle="--", label="Linear Regression")
    ax.plot(test_dates, preds["Random Forest"], color=PALETTE["teal"], lw=1.6, label="Random Forest")
    ax.plot(test_dates, preds["LSTM"], color=PALETTE["coral"], lw=1.8, label="LSTM (NumPy)")
    ax.set_title("Test-Set Case Predictions vs. Ground Truth")
    ax.set_ylabel("Daily New Cases")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    # 2. Recent History + 14-Day Future Forecast
    ax = axes[0, 1]
    hist_dates = pd.to_datetime(forecast_results["recent_history_dates"])
    hist_cases = forecast_results["recent_history_cases"]
    fut_dates = pd.to_datetime(forecast_results["future_dates"])
    fut_preds = forecast_results["future_forecast"]

    ax.plot(hist_dates, hist_cases, color=PALETTE["navy"], lw=2.0, label="Observed (Last 60d)")
    ax.axvline(hist_dates[-1], color="#64748B", linestyle=":", lw=1.4)
    ax.plot(fut_dates, fut_preds["Linear Regression"], color=PALETTE["amber"], marker="o", ms=3.5, lw=1.6, label="LR Forecast (+14d)")
    ax.plot(fut_dates, fut_preds["Random Forest"], color=PALETTE["teal"], marker="s", ms=3.5, lw=1.6, label="RF Forecast (+14d)")
    ax.plot(fut_dates, fut_preds["LSTM"], color=PALETTE["coral"], marker="^", ms=4.0, lw=1.9, label="LSTM Forecast (+14d)")
    ax.set_title("14-Day Ahead COVID-19 Case Trajectory Forecast")
    ax.set_ylabel("Predicted Daily Cases")
    ax.legend(loc="best", fontsize=8.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    # 3. Error Comparison (MAE & RMSE)
    ax = axes[1, 0]
    models = ["Linear Regression", "Random Forest", "LSTM"]
    metrics = forecast_results["metrics"]
    mae_vals = [metrics[m]["mae"] for m in models]
    rmse_vals = [metrics[m]["rmse"] for m in models]
    mx = np.arange(len(models))
    b1 = ax.bar(mx - 0.18, mae_vals, 0.36, color=PALETTE["teal"], label="MAE")
    b2 = ax.bar(mx + 0.18, rmse_vals, 0.36, color=PALETTE["navy"], label="RMSE")
    ax.set_xticks(mx)
    ax.set_xticklabels(models)
    ax.set_ylabel("Error (Daily Cases)")
    ax.set_title("Forecasting Model Error Comparison (Lower is Better)")
    ax.set_ylim(0, max(rmse_vals) * 1.18)
    ax.legend(loc="upper left")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:,.0f}", ha="center", va="bottom", fontsize=8.5)

    # 4. LSTM Training & Validation Loss Curve
    ax = axes[1, 1]
    hist = forecast_results["lstm_history"]
    epochs = np.arange(1, len(hist["train_losses"]) + 1)
    ax.plot(epochs, hist["train_losses"], color=PALETTE["navy"], lw=2.0, label="Train MSE Loss")
    if hist["val_losses"]:
        ax.plot(epochs, hist["val_losses"], color=PALETTE["coral"], lw=2.0, linestyle="--", label="Validation MSE Loss")
    ax.set_title("LSTM Forecaster Convergence (BPTT + Adam)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Scaled MSE Loss")
    ax.legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = save_dir / "03_ml_forecasting_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_patient_identification_results(
    clean_pat: pd.DataFrame,
    patient_results: Dict[str, Any],
    save_dir: Path = OUTPUT_FIGURES_DIR,
) -> Path:
    """Create 2x2 figure for patient identification metrics, feature importance, and clinical vitals."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "COVID-19 Tracer: Patient Identification Models & Clinical Risk Insights",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # 1. Classification Metrics Comparison
    ax = axes[0, 0]
    models = ["Linear Regression", "Random Forest", "LSTM", "Ensemble"]
    metrics = patient_results["metrics"]
    acc = [metrics[m]["accuracy"] * 100 for m in models]
    f1 = [metrics[m]["f1_score"] * 100 for m in models]
    auc = [metrics[m]["roc_auc"] * 100 for m in models]

    mx = np.arange(len(models))
    w = 0.25
    ax.bar(mx - w, acc, w, color=PALETTE["navy"], label="Accuracy (%)")
    ax.bar(mx, f1, w, color=PALETTE["teal"], label="F1-Score (%)")
    ax.bar(mx + w, auc, w, color=PALETTE["coral"], label="ROC-AUC (%)")
    ax.set_xticks(mx)
    ax.set_xticklabels(models, rotation=10)
    ax.set_ylim(50, 114)
    ax.set_ylabel("Score (%)")
    ax.set_title("Patient Identification Performance Across ML Models")
    ax.legend(loc="upper center", ncol=3, fontsize=9)

    # 2. Top 10 Clinical Feature Importances (Random Forest)
    ax = axes[0, 1]
    top_feats = patient_results["feature_importance"][:10][::-1]
    feat_names = [f["feature"].replace("_", " ").title() for f in top_feats]
    feat_vals = [f["importance"] for f in top_feats]
    bars = ax.barh(feat_names, feat_vals, color=PALETTE["purple"], edgecolor="white")
    ax.set_title("Top 10 Clinical Predictors (Random Forest Importance)")
    ax.set_xlabel("Relative Importance")
    for bar, val in zip(bars, feat_vals):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, max(feat_vals) * 1.18)

    # 3. Fever vs SpO2 Clinical Separation Scatter
    ax = axes[1, 0]
    neg = clean_pat[clean_pat["covid_positive"] == 0]
    pos = clean_pat[clean_pat["covid_positive"] == 1]
    ax.scatter(
        neg["fever_temp_c"],
        neg["oxygen_saturation_spo2"],
        alpha=0.45,
        s=20,
        color=PALETTE["teal"],
        label="COVID-19 Negative",
    )
    ax.scatter(
        pos["fever_temp_c"],
        pos["oxygen_saturation_spo2"],
        alpha=0.50,
        s=22,
        color=PALETTE["coral"],
        label="COVID-19 Positive",
    )
    ax.axhline(94.0, color="#B91C1C", linestyle="--", lw=1.3, label="Hypoxia Threshold (94%)")
    ax.axvline(37.5, color="#B45309", linestyle=":", lw=1.3, label="Fever Threshold (37.5 C)")
    ax.set_xlabel("Body Temperature (C)")
    ax.set_ylabel("Oxygen Saturation SpO2 (%)")
    ax.set_title("Clinical Vital Separation: Temperature vs. SpO2")
    ax.legend(loc="lower left", fontsize=8.5)

    # 4. LSTM Patient Classifier Training Curve
    ax = axes[1, 1]
    hist = patient_results["lstm_history"]
    epochs = np.arange(1, len(hist["train_losses"]) + 1)
    ax.plot(epochs, hist["train_losses"], color=PALETTE["navy"], lw=2.0, label="Train BCE Loss")
    if hist["val_losses"]:
        ax.plot(epochs, hist["val_losses"], color=PALETTE["coral"], lw=2.0, linestyle="--", label="Validation BCE Loss")
    ax.set_title("LSTM Patient Classifier Convergence (5-Day Symptom Sequence)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary Cross-Entropy Loss")
    ax.legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = save_dir / "04_patient_identification_and_precautions.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_all_visualizations(
    clean_ts: pd.DataFrame,
    clean_pat: pd.DataFrame,
    eda_summary: Dict[str, Any],
    forecast_results: Dict[str, Any],
    patient_results: Dict[str, Any],
    save_dir: Path = OUTPUT_FIGURES_DIR,
) -> List[Path]:
    """Generate and persist all four Matplotlib visual analytics figures."""
    ensure_directories()
    save_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_global_trends(clean_ts, save_dir=save_dir),
        plot_country_and_eda_summary(clean_ts, eda_summary, save_dir=save_dir),
        plot_forecasting_results(forecast_results, save_dir=save_dir),
        plot_patient_identification_results(clean_pat, patient_results, save_dir=save_dir),
    ]
    for path in paths:
        logger.info("Saved Matplotlib visualization: %s", path)
    return paths
