"""
AI stock-picks backtest: equal-weight portfolios per model vs SPY (and QQQ).
Educational only. Not investment advice.

Usage:
  python backtest.py --picks picks.csv --cutoff 2024-09-01 --end 2025-09-01 --out out_real
  python backtest.py --picks picks_PLACEHOLDER.csv --out out_placeholder --label PLACEHOLDER

picks.csv columns: model,ticker
Random control: seed 42 -> one random 10-stock equal-weight portfolio, plus 1,000 random draws (same seed
      stream) from the S&P 500 constituents as of 1 Sep 2024 (sp500_universe_20240901.csv). Shows where the
      model's portfolio lands in the range of luck-only 10-stock portfolios.
Data: Yahoo Finance via yfinance (auto_adjust=True -> dividend/split adjusted closes).
      (stooq was tried as a fallback and is blocked by a JS challenge from this box.)
Entry = first trading-day close AFTER the cutoff; exit = last close on/before --end.
Buy-and-hold (no rebalancing): each stock starts at equal weight, then drifts.
"""
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yfinance as yf

BENCH = ["SPY", "QQQ"]
START_VALUE = 10_000

def load_picks(path):
    p = pd.read_csv(path, comment="#").dropna()
    p["ticker"] = p["ticker"].str.strip().str.upper().str.replace(".", "-", regex=False)
    p["model"] = p["model"].str.strip()
    return p.drop_duplicates()

def download(tickers, start, end):
    px = yf.download(sorted(set(tickers)), start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series): px = px.to_frame()
    return px.dropna(how="all")

def portfolio_curve(px, tickers):
    """Equal-weight buy-and-hold growth of $START_VALUE. Missing tickers are reported, not hidden."""
    have = [t for t in tickers if t in px and px[t].notna().sum() > 0]
    missing = sorted(set(tickers) - set(have))
    sub = px[have].ffill()
    first = sub.apply(lambda s: s.dropna().iloc[0])
    per_stock = (sub / first) * (START_VALUE / len(have))
    return per_stock.sum(axis=1), missing

def metrics(curve):
    r = curve.pct_change().dropna()
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    total = curve.iloc[-1] / curve.iloc[0] - 1
    dd = (curve / curve.cummax() - 1).min()
    return {"Total return %": total * 100,
            "CAGR %": ((1 + total) ** (1 / years) - 1) * 100,
            "Max drawdown %": dd * 100,
            "Volatility % (ann.)": r.std() * np.sqrt(252) * 100,
            "End value $": curve.iloc[-1]}

def overlap(tickers, top10):
    """Share of SPY top-10 names the portfolio holds, and the SPY weight those names carry."""
    held = [t for t in top10["ticker"] if t in set(tickers)]
    w = top10.set_index("ticker")["weight_pct"].reindex(held).sum() if "weight_pct" in top10 and top10["weight_pct"].notna().any() else np.nan
    return len(held), w, held

def load_top10(path):
    try:
        t = pd.read_csv(path, comment="#")
        t = t.dropna(subset=["ticker"])
        if len(t): return t, "as-of-cutoff file"
    except Exception: pass
    h = yf.Ticker("SPY").funds_data.top_holdings.reset_index()
    h.columns = ["ticker", "name", "weight"]
    h["weight_pct"] = h["weight"] * 100
    return h[["ticker", "weight_pct"]], "TODAY's holdings (LOOK-AHEAD - replace with as-of-cutoff file)"

def random_control(a, px_picks, picks, curves, notes):
    """Seeded random 10-stock equal-weight portfolios from the as-of-cutoff S&P 500 universe."""
    if not os.path.exists(a.universe): return None
    uni = pd.read_csv(a.universe)["ticker"].str.upper().str.replace(".", "-", regex=False)
    uni = [t for t in uni.drop_duplicates() if t != "GOOG"]          # GOOG/GOOGL are one company: keep GOOGL
    end = (pd.Timestamp(a.end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    cache = os.path.join(a.out, "universe_prices.csv")
    if os.path.exists(cache): up = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        parts = [download(uni[i:i+100], a.cutoff, end) for i in range(0, len(uni), 100)]
        up = pd.concat(parts, axis=1); up = up.loc[:, ~up.columns.duplicated()]
        up.to_csv(cache)
    up = up[up.index > pd.Timestamp(a.cutoff)]
    ok = [t for t in uni if t in up and up[t].notna().sum() > 0.9 * len(up) and up[t].dropna().index[0] == up.index[0]]
    dropped = sorted(set(uni) - set(ok))
    notes.append(f"Random control universe: {len(ok)} of {len(uni)} constituents had full price history on Yahoo; "
                 f"{len(dropped)} dropped (acquired, delisted or renamed since): {dropped}. "
                 "This is a survivorship bias in the control (it slightly favours the random portfolios).")
    first = up[ok].ffill().apply(lambda s: s.dropna().iloc[0]); rel = (up[ok].ffill() / first)   # growth per stock
    rng = np.random.default_rng(a.seed)
    seed_pick = [str(t) for t in rng.choice(ok, 10, replace=False)]
    seed_curve = rel[seed_pick].mean(axis=1) * START_VALUE
    draws = []
    for _ in range(a.n_draws):
        cols = rng.choice(len(ok), 10, replace=False)
        c = rel.iloc[:, cols].mean(axis=1) * START_VALUE
        m = metrics(c); draws.append({"Total return %": m["Total return %"], "Max drawdown %": m["Max drawdown %"],
                                      "Volatility %": m["Volatility % (ann.)"]})
    draws = pd.DataFrame(draws)
    return {"seed_curve": seed_curve, "seed_pick": seed_pick, "draws": draws, "ok": ok, "dropped": dropped}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", required=True)
    ap.add_argument("--cutoff", default="2024-09-01")
    ap.add_argument("--end", default="2025-09-01")
    ap.add_argument("--top10", default=os.path.join(os.path.dirname(__file__), "spy_top10_at_cutoff.csv"))
    ap.add_argument("--universe", default=os.path.join(os.path.dirname(__file__), "sp500_universe_20240901.csv"))
    ap.add_argument("--n-draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="out")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    picks = load_picks(a.picks)
    end = (pd.Timestamp(a.end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # yfinance end is exclusive
    px = download(list(picks.ticker) + BENCH, a.cutoff, end)
    px = px[px.index > pd.Timestamp(a.cutoff)]               # first close AFTER the cutoff
    print(f"Data source: Yahoo Finance (yfinance). Window {px.index[0].date()} -> {px.index[-1].date()}, {len(px)} trading days")

    curves, rows, notes = {}, [], []
    for m, g in picks.groupby("model", sort=False):
        c, miss = portfolio_curve(px, list(g.ticker))
        curves[m] = c
        if miss: notes.append(f"{m}: no price data for {miss} (excluded)")
    for b in BENCH: curves[b] = (px[b] / px[b].dropna().iloc[0]) * START_VALUE

    # ---- random control -------------------------------------------------
    rc = random_control(a, px, picks, curves, notes)
    if rc is not None:
        curves["RANDOM_10 (seed %d)" % a.seed] = rc["seed_curve"]

    top10, top10_src = load_top10(a.top10)
    for name, c in curves.items():
        row = {"Portfolio": name, **metrics(c)}
        if name in set(picks.model):
            n, w, held = overlap(list(picks[picks.model == name].ticker), top10)
            row["Held of SPY top-10 (count)"] = n
            row["SPY weight of those names %"] = w
            row["Overlap names"] = ", ".join(held)
            row["# picks"] = int((picks.model == name).sum())
        rows.append(row)
    table = pd.DataFrame(rows).round(2)

    tag = f"[{a.label}] " if a.label else ""
    dist = pd.DataFrame()
    if rc is not None:
        d = rc["draws"]
        dist = pd.DataFrame({"Statistic": ["Draws", "Median total return %", "5th pct", "25th pct", "75th pct", "95th pct",
                                           "Median max drawdown %"],
                             "Value": [len(d), d["Total return %"].median(), *d["Total return %"].quantile([.05, .25, .75, .95]),
                                       d["Max drawdown %"].median()]}).round(2)
        for name in list(picks.model.unique()) + BENCH:
            v = table.loc[table.Portfolio == name, "Total return %"].iloc[0]
            pct = (d["Total return %"] < v).mean() * 100
            table.loc[table.Portfolio == name, "Percentile vs 1,000 random-10"] = round(pct, 1)
        table["Percentile vs 1,000 random-10"] = table["Percentile vs 1,000 random-10"]
    table.to_csv(f"{a.out}/results.csv", index=False)
    with pd.ExcelWriter(f"{a.out}/results.xlsx") as xl:
        table.to_excel(xl, sheet_name="Results", index=False)
        pd.DataFrame(curves).round(2).to_excel(xl, sheet_name="Growth of $10k")
        picks.to_excel(xl, sheet_name="Picks", index=False)
        if rc is not None:
            pd.DataFrame({"seed_%d_random_picks" % a.seed: rc["seed_pick"]}).to_excel(xl, sheet_name="Random seed picks", index=False)
            rc["draws"].round(2).to_excel(xl, sheet_name="Random draws", index=False)
            dist.to_excel(xl, sheet_name="Random summary", index=False)
        pd.DataFrame({"Info": [f"{tag}Source: Yahoo Finance via yfinance, adjusted closes",
                               f"Window: {px.index[0].date()} to {px.index[-1].date()}",
                               f"SPY top-10 weights: {top10_src}",
                               "Educational only. Not investment advice. Past performance is not a forecast.",
                               *notes]}).to_excel(xl, sheet_name="Notes", index=False)

    fig, ax = plt.subplots(figsize=(12, 6.75))
    for name, c in curves.items():
        ax.plot(c.index, c.values, lw=3 if name in BENCH else 2, ls="--" if name in BENCH else "-", label=name)
    ax.axhline(START_VALUE, color="grey", lw=.8)
    ax.set_title(f"{tag}Growth of $10,000, equal-weight picks vs index ({px.index[0].date()} to {px.index[-1].date()})")
    ax.set_ylabel("USD"); ax.grid(alpha=.3); ax.legend()
    fig.text(.5, .01, "Educational only. Not investment advice. Past performance is not a forecast.", ha="center", fontsize=9)
    if a.label: fig.text(.5, .5, a.label, fontsize=60, color="red", alpha=.15, ha="center", va="center", rotation=20)
    fig.savefig(f"{a.out}/growth_of_10k.png", dpi=150, bbox_inches="tight")

    if rc is not None:
        fig2, ax2 = plt.subplots(figsize=(12, 6.75))
        ax2.hist(rc["draws"]["Total return %"], bins=40, color="#9ca3af", edgecolor="white")
        for name in list(picks.model.unique()) + BENCH:
            v = table.loc[table.Portfolio == name, "Total return %"].iloc[0]
            ax2.axvline(v, lw=3, label=f"{name}: {v:.1f}%", color={"SPY": "green", "QQQ": "red"}.get(name))
        ax2.set_title(f"{tag}Where does the model land among {a.n_draws:,} random 10-stock portfolios?")
        ax2.set_xlabel("Total return over the window (%)"); ax2.set_ylabel("Number of random portfolios"); ax2.legend()
        fig2.text(.5, .01, "Educational only. Not investment advice. Past performance is not a forecast.", ha="center", fontsize=9)
        if a.label: fig2.text(.5, .5, a.label, fontsize=60, color="red", alpha=.15, ha="center", va="center", rotation=20)
        fig2.savefig(f"{a.out}/random_distribution.png", dpi=150, bbox_inches="tight")

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print(f"{tag}SPY top-10 weights source: {top10_src}")
    print(table.drop(columns=["Overlap names"], errors="ignore").to_string(index=False))
    if rc is not None:
        print(dist.to_string(index=False)); print("Seed random picks:", rc["seed_pick"])
    for n in notes: print("NOTE:", n)

if __name__ == "__main__":
    sys.exit(main())
