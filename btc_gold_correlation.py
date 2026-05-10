"""Rolling 30-day correlation between BTC-USD and Gold daily returns.

Data source: Yahoo Finance (BTC-USD, GC=F gold futures front-month).
Window: 30 trading days, plotted Jan 2026 - May 2026.
"""

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

START_FETCH = "2025-11-15"
END_FETCH = "2026-05-11"
PLOT_START = "2026-01-01"
WINDOW = 7


def fetch_close(ticker: str) -> pd.Series:
    df = yf.download(ticker, start=START_FETCH, end=END_FETCH, progress=False, auto_adjust=True)
    s = df["Close"]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return s.rename(ticker)


btc = fetch_close("BTC-USD")
gold = fetch_close("GC=F")

prices = pd.concat([btc, gold], axis=1).dropna()
prices.columns = ["BTC", "Gold"]
returns = prices.pct_change().dropna()

rolling_corr = returns["BTC"].rolling(WINDOW).corr(returns["Gold"])
rolling_corr_plot = rolling_corr.loc[PLOT_START:]

# Iran-Israel-US conflict reference date (user-supplied context).
conflict_start = pd.Timestamp("2026-02-15")

fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

ax1 = axes[0]
norm = prices.loc[PLOT_START:] / prices.loc[PLOT_START:].iloc[0] * 100
ax1.plot(norm.index, norm["BTC"], label="BTC-USD (rebased=100)", color="#f2a900", linewidth=1.6)
ax1.plot(norm.index, norm["Gold"], label="Gold GC=F (rebased=100)", color="#888888", linewidth=1.6)
ax1.axhline(100, color="black", linewidth=0.5, linestyle=":")
ax1.axvline(conflict_start, color="red", linewidth=0.8, linestyle="--", alpha=0.6)
ax1.text(conflict_start, ax1.get_ylim()[1] * 0.98 if False else norm.values.max(),
         " Iran/Israel/US escalation", color="red", fontsize=8, va="top")
ax1.set_ylabel("Price (Jan 2 2026 = 100)")
ax1.set_title("BTC vs Gold — rebased prices and 30-day rolling return correlation")
ax1.legend(loc="upper right")
ax1.grid(alpha=0.3)

ax2 = axes[1]
ax2.plot(rolling_corr_plot.index, rolling_corr_plot.values, color="#1f77b4", linewidth=1.6)
ax2.axhline(0, color="black", linewidth=0.5)
ax2.axhline(0.5, color="green", linewidth=0.5, linestyle=":")
ax2.axhline(-0.5, color="red", linewidth=0.5, linestyle=":")
ax2.axvline(conflict_start, color="red", linewidth=0.8, linestyle="--", alpha=0.6)
ax2.fill_between(rolling_corr_plot.index, 0, rolling_corr_plot.values,
                 where=rolling_corr_plot.values >= 0, color="green", alpha=0.15)
ax2.fill_between(rolling_corr_plot.index, 0, rolling_corr_plot.values,
                 where=rolling_corr_plot.values < 0, color="red", alpha=0.15)
ax2.set_ylim(-1, 1)
ax2.set_ylabel(f"{WINDOW}d rolling corr(BTC, Gold)")
ax2.set_xlabel("Date")
ax2.grid(alpha=0.3)

plt.tight_layout()
out = "/home/user/claude-code-repo-default/btc_gold_correlation_7d.png"
plt.savefig(out, dpi=130)
print(f"Saved {out}")

# Summary stats for the user.
last_90d = returns.loc[returns.index >= (returns.index.max() - pd.Timedelta(days=90))]
print("\nLast-90-day pairwise correlation (BTC, Gold):",
      round(last_90d["BTC"].corr(last_90d["Gold"]), 3))
print("Rolling 30d corr — latest value:", round(rolling_corr.iloc[-1], 3))
print("Rolling 30d corr — Jan 2026 mean:",
      round(rolling_corr.loc["2026-01":"2026-01"].mean(), 3))
print("Rolling 30d corr — Feb 2026 mean:",
      round(rolling_corr.loc["2026-02":"2026-02"].mean(), 3))
print("Rolling 30d corr — Mar 2026 mean:",
      round(rolling_corr.loc["2026-03":"2026-03"].mean(), 3))
print("Rolling 30d corr — Apr 2026 mean:",
      round(rolling_corr.loc["2026-04":"2026-04"].mean(), 3))
print("Rolling 30d corr — May 2026 mean:",
      round(rolling_corr.loc["2026-05":"2026-05"].mean(), 3))

print("\nCumulative return Jan 2 -> latest:")
cum = prices.loc[PLOT_START:].iloc[[0, -1]]
print((cum.iloc[-1] / cum.iloc[0] - 1).round(3) * 100)
