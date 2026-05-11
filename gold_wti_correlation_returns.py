"""Gold vs WTI rolling correlation, but plotting daily RETURNS (not prices).

Top panel: daily % returns for Gold and WTI (so you can eyeball co-movement
of returns, which is what the correlation is actually computed on).
Middle: 7-day rolling return correlation.
Bottom: 30-day rolling return correlation.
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
returns = prices.pct_change().dropna() * 100  # in percent

corr_7d = (returns["Gold"] / 100).rolling(7).corr(returns["WTI"] / 100)
corr_30d = (returns["Gold"] / 100).rolling(30).corr(returns["WTI"] / 100)

returns_plot = returns.loc[PLOT_START:]
corr_7d_plot = corr_7d.loc[PLOT_START:]
corr_30d_plot = corr_30d.loc[PLOT_START:]

conflict_start = pd.Timestamp("2026-02-15")

fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True,
                        gridspec_kw={"height_ratios": [2, 1, 1]})

ax1 = axes[0]
width = 0.4
idx = returns_plot.index
ax1.bar(idx, returns_plot["Gold"], width=1.0, color="#d4af37", alpha=0.7, label="Gold daily return")
ax1.bar(idx, returns_plot["WTI"], width=1.0, color="#222222", alpha=0.5, label="WTI daily return")
ax1.axhline(0, color="black", linewidth=0.5)
ax1.axvline(conflict_start, color="red", linewidth=0.8, linestyle="--", alpha=0.6)
ax1.text(conflict_start, returns_plot.values.max(), " Iran/Israel/US escalation",
         color="red", fontsize=8, va="top")
ax1.set_ylabel("Daily return (%)")
ax1.set_title("Gold vs WTI — daily returns and rolling return correlations")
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
out = "/home/user/claude-code-repo-default/gold_wti_correlation_returns.png"
plt.savefig(out, dpi=130)
print(f"Saved {out}")

# Sanity check
print("\nGold daily return stats (%):")
print(returns_plot["Gold"].describe().round(3))
print("\nWTI daily return stats (%):")
print(returns_plot["WTI"].describe().round(3))
