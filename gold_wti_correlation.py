"""Rolling correlation between Gold (GC=F) and WTI Crude (CL=F) daily returns.

Plots 7-day and 30-day rolling correlations side by side, Jan-May 2026.
"""

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

START_FETCH = "2025-11-15"
END_FETCH = "2026-05-11"
PLOT_START = "2026-01-01"


def fetch_close(ticker: str) -> pd.Series:
    df = yf.download(ticker, start=START_FETCH, end=END_FETCH, progress=False, auto_adjust=True)
    s = df["Close"]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return s.rename(ticker)


gold = fetch_close("GC=F")
wti = fetch_close("CL=F")

prices = pd.concat([gold, wti], axis=1).dropna()
prices.columns = ["Gold", "WTI"]
returns = prices.pct_change().dropna()

corr_7d = returns["Gold"].rolling(7).corr(returns["WTI"])
corr_30d = returns["Gold"].rolling(30).corr(returns["WTI"])

corr_7d_plot = corr_7d.loc[PLOT_START:]
corr_30d_plot = corr_30d.loc[PLOT_START:]

conflict_start = pd.Timestamp("2026-02-15")

fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True,
                        gridspec_kw={"height_ratios": [2, 1, 1]})

ax1 = axes[0]
norm = prices.loc[PLOT_START:] / prices.loc[PLOT_START:].iloc[0] * 100
ax1.plot(norm.index, norm["Gold"], label="Gold GC=F (rebased=100)", color="#d4af37", linewidth=1.6)
ax1.plot(norm.index, norm["WTI"], label="WTI Crude CL=F (rebased=100)", color="#222222", linewidth=1.6)
ax1.axhline(100, color="black", linewidth=0.5, linestyle=":")
ax1.axvline(conflict_start, color="red", linewidth=0.8, linestyle="--", alpha=0.6)
ax1.text(conflict_start, norm.values.max(), " Iran/Israel/US escalation",
         color="red", fontsize=8, va="top")
ax1.set_ylabel("Price (Jan 2 2026 = 100)")
ax1.set_title("Gold vs WTI Crude — rebased prices and rolling return correlations")
ax1.legend(loc="best")
ax1.grid(alpha=0.3)

for ax, series, label in [(axes[1], corr_7d_plot, "7d rolling corr"),
                          (axes[2], corr_30d_plot, "30d rolling corr")]:
    ax.plot(series.index, series.values, color="#1f77b4", linewidth=1.6)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axhline(0.5, color="green", linewidth=0.5, linestyle=":")
    ax.axhline(-0.5, color="red", linewidth=0.5, linestyle=":")
    ax.axvline(conflict_start, color="red", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.fill_between(series.index, 0, series.values,
                    where=series.values >= 0, color="green", alpha=0.15)
    ax.fill_between(series.index, 0, series.values,
                    where=series.values < 0, color="red", alpha=0.15)
    ax.set_ylim(-1, 1)
    ax.set_ylabel(label + "\n(Gold, WTI)")
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Date")

plt.tight_layout()
out = "/home/user/claude-code-repo-default/gold_wti_correlation.png"
plt.savefig(out, dpi=130)
print(f"Saved {out}")


def summary(series: pd.Series, name: str) -> None:
    print(f"\n--- {name} ---")
    print("Latest value:", round(series.iloc[-1], 3))
    for m in ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05"]:
        v = series.loc[m:m].mean()
        print(f"  {m} mean: {round(v, 3)}")


summary(corr_7d, "7-day rolling corr(Gold, WTI)")
summary(corr_30d, "30-day rolling corr(Gold, WTI)")

cum = prices.loc[PLOT_START:].iloc[[0, -1]]
print("\nCumulative return Jan 2 -> latest (%):")
print(((cum.iloc[-1] / cum.iloc[0] - 1) * 100).round(2))

# Correlation between the two rolling correlation series themselves
joined = pd.concat([corr_7d, corr_30d], axis=1).dropna()
joined.columns = ["c7", "c30"]
print("\nCorrelation between 7d-rolling-corr and 30d-rolling-corr series:",
      round(joined["c7"].corr(joined["c30"]), 3))
