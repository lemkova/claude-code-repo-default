"""Test: did gold start behaving like a risk asset in 2026?

If true:
  - Gold-SPY rolling correlation should rise (esp. late in the period).
  - Gold-BTC correlation should rise.
  - On equity DOWN days, gold should be more likely to fall too.
  - Downside beta of gold to SPY should turn positive.
"""

import matplotlib.pyplot as plt
import numpy as np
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
spy = fetch_close("SPY")
btc = fetch_close("BTC-USD")

prices = pd.concat([gold, spy, btc], axis=1).dropna()
prices.columns = ["Gold", "SPY", "BTC"]
rets = prices.pct_change().dropna()

# Rolling correlations vs SPY
corr_gold_spy_7 = rets["Gold"].rolling(7).corr(rets["SPY"])
corr_gold_spy_30 = rets["Gold"].rolling(30).corr(rets["SPY"])
corr_gold_btc_30 = rets["Gold"].rolling(30).corr(rets["BTC"])
corr_btc_spy_30 = rets["BTC"].rolling(30).corr(rets["SPY"])

# Two-regime test: split YTD into early vs late
mid = pd.Timestamp("2026-03-15")
early = rets.loc[PLOT_START:mid]
late = rets.loc[mid:]


def regime_stats(r: pd.DataFrame, label: str) -> dict:
    spy_down = r[r["SPY"] < 0]
    spy_up = r[r["SPY"] > 0]
    # OLS beta of Gold to SPY, full + downside subset
    def beta(y: pd.Series, x: pd.Series) -> float:
        if len(x) < 3:
            return float("nan")
        cov = np.cov(y, x, ddof=0)[0, 1]
        var = np.var(x, ddof=0)
        return cov / var if var > 0 else float("nan")

    return {
        "label": label,
        "n": len(r),
        "corr_gold_spy": r["Gold"].corr(r["SPY"]),
        "corr_gold_btc": r["Gold"].corr(r["BTC"]),
        "beta_gold_spy_full": beta(r["Gold"], r["SPY"]),
        "beta_gold_spy_downside": beta(spy_down["Gold"], spy_down["SPY"]),
        "pct_gold_down_when_spy_down": (spy_down["Gold"] < 0).mean(),
        "pct_gold_up_when_spy_up": (spy_up["Gold"] > 0).mean(),
        "gold_mean_on_spy_down_bps": spy_down["Gold"].mean() * 1e4,
        "gold_mean_on_spy_up_bps": spy_up["Gold"].mean() * 1e4,
    }


early_s = regime_stats(early, "Jan 2 – Mar 15 (early)")
late_s = regime_stats(late, "Mar 15 – May 10 (late)")

print(f"{'metric':45} {'EARLY':>12} {'LATE':>12}")
print("-" * 71)
for k in ["n", "corr_gold_spy", "corr_gold_btc", "beta_gold_spy_full",
          "beta_gold_spy_downside", "pct_gold_down_when_spy_down",
          "pct_gold_up_when_spy_up", "gold_mean_on_spy_down_bps",
          "gold_mean_on_spy_up_bps"]:
    e = early_s[k]
    l = late_s[k]
    if isinstance(e, float):
        print(f"{k:45} {e:12.3f} {l:12.3f}")
    else:
        print(f"{k:45} {e:12} {l:12}")

# Plot
fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True,
                        gridspec_kw={"height_ratios": [2, 1, 1]})

ax1 = axes[0]
norm = prices.loc[PLOT_START:] / prices.loc[PLOT_START:].iloc[0] * 100
ax1.plot(norm.index, norm["Gold"], label="Gold (rebased=100)", color="#d4af37", linewidth=1.6)
ax1.plot(norm.index, norm["SPY"], label="SPY", color="#1f77b4", linewidth=1.6)
ax1.plot(norm.index, norm["BTC"], label="BTC", color="#f2a900", linewidth=1.6)
ax1.axhline(100, color="black", linewidth=0.5, linestyle=":")
ax1.axvline(mid, color="purple", linewidth=0.8, linestyle="--", alpha=0.5)
ax1.text(mid, norm.values.max(), " regime split", color="purple", fontsize=8, va="top")
ax1.set_ylabel("Price (Jan 2 2026 = 100)")
ax1.set_title("Is gold turning into a risk asset?")
ax1.legend(loc="best")
ax1.grid(alpha=0.3)

ax2 = axes[1]
plot_7 = corr_gold_spy_7.loc[PLOT_START:]
plot_30 = corr_gold_spy_30.loc[PLOT_START:]
ax2.plot(plot_7.index, plot_7.values, color="#aaaaaa", linewidth=1.0, label="7d")
ax2.plot(plot_30.index, plot_30.values, color="#1f77b4", linewidth=1.8, label="30d")
ax2.axhline(0, color="black", linewidth=0.5)
ax2.axvline(mid, color="purple", linewidth=0.8, linestyle="--", alpha=0.5)
ax2.set_ylim(-1, 1)
ax2.set_ylabel("corr(Gold, SPY)")
ax2.legend(loc="best")
ax2.grid(alpha=0.3)

ax3 = axes[2]
plot_gb = corr_gold_btc_30.loc[PLOT_START:]
plot_bs = corr_btc_spy_30.loc[PLOT_START:]
ax3.plot(plot_gb.index, plot_gb.values, color="#d4af37", linewidth=1.8, label="30d corr(Gold, BTC)")
ax3.plot(plot_bs.index, plot_bs.values, color="#888888", linewidth=1.2, label="30d corr(BTC, SPY)")
ax3.axhline(0, color="black", linewidth=0.5)
ax3.axvline(mid, color="purple", linewidth=0.8, linestyle="--", alpha=0.5)
ax3.set_ylim(-1, 1)
ax3.set_ylabel("rolling correlation")
ax3.set_xlabel("Date")
ax3.legend(loc="best")
ax3.grid(alpha=0.3)

plt.tight_layout()
out = "/home/user/claude-code-repo-default/gold_risk_asset_test.png"
plt.savefig(out, dpi=130)
print(f"\nSaved {out}")
