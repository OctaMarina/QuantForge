"""Part 2 of binance_okx_meta_label_transfer.ipynb: meta-models, probabilities, economics, diagnostics, decision.

``add_cells(md, code)`` appends the cells to the builder of build_meta_transfer_notebook.py.  The conclusions are read
from meta_transfer_narrative.md when it exists (written from the executed outputs).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def add_cells(md, code):
    # =================================================================================================================
    md(r"""
## 8. B: the Binance-trained model, frozen per test window

**Target model results start here.** One model per strategy and timeframe (Donchian 4h, RSI 1d, TIS 4h, OBVOSC 1d),
fitted with `quant_forge.metalabeling.run_walk_forward` at each quarterly cutoff on the `SEEN` Binance trades that
exited before it. The OKX events are passed in the same table under asset labels outside the training universe, so
they are only ever predicted, never trained on. TIS-E and TIS-U share the TIS model (same Binance training data,
different OKX events).
""")

    code(r"""
TAB, RES, PRED = {}, {}, {}
for m, (s, iv) in M.MODELS.items():
    t = time.time()
    b = BEV[m].assign(y=BEV[m]["y_binance"], trade_return=BEV[m]["net_binance"])
    o = pd.concat([OEV[c.key] for c in M.CONFIGS if c.model == m], ignore_index=True)
    o = o.assign(y=o["y_primary"], trade_return=o["net_primary"])
    tab = pd.concat([b, o], ignore_index=True)
    tab["strategy"] = m                                     # the library groups by this column: one model per strategy
    TAB[m] = tab
    RES[m] = T.walk_forward(m, tab, WINDOWS, CANDS[m])
    pr = pd.concat([r.predictions for r in RES[m].values()], ignore_index=True)
    PRED[m] = pr[["row", "p", "p_LR-FULL_raw", "prior", "window"]].join(tab, on="row")
    okx = tab.index[tab["venue"].eq("OKX")]
    missing = set(okx) - set(pr["row"])
    assert not missing, f"{m}: OKX events without a B prediction: {len(missing)}"
    print(f"{m:7s} {len(RES[m])} of {len(WINDOWS)} windows fitted; {len(okx)} OKX events predicted "
          f"({int(tab.loc[okx, 'in_test'].astype(bool).sum())} in the test); {time.time() - t:.0f} s")
FITS = pd.concat([T.fit_diagnostics(RES[m]) for m in RES], ignore_index=True)
CONSTS = {m: {k: r.diagnostics["constants"] for k, r in RES[m].items()} for m in RES}
display(Markdown("**Fits per cutoff**: training size, chosen `C`, training win rate and break-even win rate `p_be`, and "
                 "whether the inner purged cross-validation beat the constant (win-rate) model:"))
for col, f in (("training trades", "{:.0f}"), ("C", "{:g}"), ("training win rate", "{:.3f}"), ("p_be", "{:.3f}"),
               ("beats prior (inner)", "{}")):
    print(col); display(FITS.pivot_table(index="model", columns="window", values=col, aggfunc="first", sort=False))
print(f"C at the grid minimum ({min(g['C'] for g in qm.lr_spec().grid)}) in {np.mean(np.isclose(FITS['C'], 0.003)):.0%} of "
      f"{len(FITS)} fits; inner log loss below the training prior in {FITS['beats prior (inner)'].mean():.0%}")
""")

    md(r"""
### Do the features mean the same thing on OKX?

Two checks of transfer fidelity, before looking at outcomes: (i) the standardised mean difference (SMD) of each
candidate feature between the OKX test events and the Binance trades of the same seven assets over the same dates,
summarised by family; (ii) for matched events, the correlation between the OKX event's feature value and its Binance
twin's, and between the two probabilities B assigns. Missing values on OKX (e.g. 365-day volume ratios on EUR books
listed in 2023) are imputed with the training medians by the model pipeline; their share is shown.
""")

    code(r"""
TEST0 = UNIV.loc[UNIV["in_matched_comparison"], "window_start"].min()
rows, twin_rows = [], []
for c in M.CONFIGS:
    P = PRED[c.model]
    o = P[(P["config"] == c.key) & P["in_test"].eq(True)]
    bref = P[P["venue"].eq("Binance") & P["asset"].isin(EVAL) & (P["decision_time"] >= TEST0)]
    btr = BEV[c.model][BEV[c.model]["label_time"] < WINDOWS[0][0]]
    sd = btr[CANDS[c.model]].std()
    smd = ((o[CANDS[c.model]].mean() - bref[CANDS[c.model]].mean()) / sd).abs()
    miss = o[CANDS[c.model]].isna().mean()
    tw = o.merge(bref, on=["asset", "decision_time"], suffixes=("", "_bin"))
    cor = pd.Series({f: tw[f].corr(tw[f + "_bin"]) for f in CANDS[c.model] if tw[f].std() > 0 and tw[f + "_bin"].std() > 0})
    fam = pd.Series({f: qf.feature_family(f) for f in CANDS[c.model]})
    for g in fam.unique():
        fs = fam.index[fam == g]
        rows.append({"configuration": c.key, "family": g, "features": len(fs), "median |SMD| OKX vs Binance": smd[fs].median(),
                     "max |SMD|": smd[fs].max(), "feature with max |SMD|": smd[fs].idxmax(),
                     "median twin correlation": cor.reindex(fs).median(), "missing share on OKX": miss[fs].mean()})
    twin_rows.append({"configuration": c.key, "matched pairs": len(tw), "corr(p_B OKX, p_B Binance twin)": tw["p"].corr(tw["p_bin"]),
                      "mean p_B OKX": tw["p"].mean(), "mean p_B Binance twin": tw["p_bin"].mean(),
                      "share of features with |SMD| > 0.5": float((smd > 0.5).mean()),
                      "worst features (|SMD|)": ", ".join(f"{k} {v:.2f}" for k, v in smd.sort_values(ascending=False).head(4).items())})
FIDELITY = pd.DataFrame(rows)
display(FIDELITY.pivot_table(index="family", columns="configuration", values="median |SMD| OKX vs Binance", sort=False).round(2))
display(Markdown("**Median correlation of feature values between matched OKX events and their Binance twins**:"))
display(FIDELITY.pivot_table(index="family", columns="configuration", values="median twin correlation", sort=False).round(2))
display(pd.DataFrame(twin_rows).set_index("configuration").round(3))
""")

    # =================================================================================================================
    md(r"""
## 9. C: the same model with its probability calibration refitted on settled OKX events

At each cutoff the eligibility rule of §3 is applied to the configuration's settled OKX pool. When eligible, a Platt
map `p_C = σ(a·logit(p_B) + b)` is fitted on the pool's **out-of-sample** B probabilities (each event's probability
from the model frozen in its own window: re-scoring old events with the current model would be in-sample, because that
model trained on the Binance twins of the same dates). `a = 1, b = 0` would leave B unchanged; `a < 1` shrinks B's
spread, `b < 0` lowers its level.
""")

    code(r"""
PC, CALTAB, C_START = {}, {}, {}
for c in M.CONFIGS:
    P = PRED[c.model]
    P = P[(P["config"] == c.key) & P["in_test"].eq(True)].sort_values(["decision_time", "asset"]).reset_index(drop=True)
    P = P.astype({"in_test": bool, "matched_binance_same_bar": bool})     # object after the Binance/OKX concat
    pc, el, tb = T.local_calibration(P, WINDOWS)
    P["p_C"], P["c_eligible"] = pc.to_numpy(), el.to_numpy()
    P["p_be"] = [CONSTS[c.model][(c.model, w)].p_be for w in P["window"]]
    P["fold"] = [next(i for i, w in enumerate(WINDOWS) if w[0] == x) for x in P["window"]]
    P["label_month"] = P["label_time"].dt.strftime("%Y-%m")
    P["decision_month"] = P["decision_time"].dt.strftime("%Y-%m")
    okx_prior = dict(zip(pd.to_datetime([str(d) for d in tb["window"]], utc=True), tb["win rate (cal. set)"]))
    P["prior_okx"] = P["window"].map(okx_prior)
    PC[c.key], CALTAB[c.key] = P, tb.assign(configuration=c.key)
    C_START[c.key] = P.loc[P["c_eligible"], "window"].min() if P["c_eligible"].any() else None
CT = pd.concat(CALTAB.values(), ignore_index=True)
display(CT.pivot_table(index="configuration", columns="window", values="eligible", aggfunc="first", sort=False))
display(Markdown("**Local Platt maps where eligible** (slope `a`, intercept `b`, calibration-set size and win rate):"))
display(CT[CT["eligible"]].set_index(["configuration", "window"])[["settled events", "wins", "losses", "slope a",
                                                                   "intercept b", "mean p_B (cal. set)", "win rate (cal. set)",
                                                                   "events in window"]].round(3))
print("first window where C runs:", {k: (v.date() if v is not None else "never") for k, v in C_START.items()})
""")

    # =================================================================================================================
    md(r"""
## 10. Probability quality on the OKX events

Log loss and Brier score of B against the **training-only historical win rate** (the Binance training win rate of the
same window: the constant model built from the same information as B). Negative differences mean the model beats the
baseline. Intervals: bootstrap of whole label months (2 000 draws). On the dates where C runs, C is compared with B and
with the OKX settled win rate at the cutoff (the constant counterpart of C's information). AUC measures ranking only.
""")

    code(r"""
def prob_compare(L, a, b, block="label_month"):
    y = L["y_primary"].to_numpy(float)
    dl = T.log_loss(L[a], y) - T.log_loss(L[b], y)
    db = T.brier(L[a], y) - T.brier(L[b], y)
    m, lo, hi = T.block_mean_ci(dl, L[block])
    mb, lob, hib = T.block_mean_ci(db, L[block])
    return {"Δ log loss": m, "LL CI low": lo, "LL CI high": hi, "Δ Brier": mb, "Brier CI low": lob, "Brier CI high": hib}


PQ, PQC = {}, {}
for c in M.CONFIGS:
    L = PC[c.key][PC[c.key]["y_primary"].notna()]
    PQ[c.key] = {"labelled events": len(L), "win rate (OKX, primary)": L["y_primary"].mean(),
                 "training win rate (Binance prior)": L["prior"].mean(), "mean p_B": L["p"].mean(),
                 "AUC B": qe.auc_safe(L["y_primary"], L["p"]), "log loss B": T.log_loss(L["p"], L["y_primary"]).mean(),
                 "log loss prior": T.log_loss(L["prior"], L["y_primary"]).mean(), **prob_compare(L, "p", "prior")}
    Lc = L[L["c_eligible"]]
    if len(Lc) and Lc["y_primary"].nunique() == 2:
        PQC[c.key] = {"labelled events where C runs": len(Lc), "win rate": Lc["y_primary"].mean(), "mean p_B": Lc["p"].mean(),
                      "mean p_C": Lc["p_C"].mean(), "mean OKX prior": Lc["prior_okx"].mean(),
                      "AUC B (= AUC C if a > 0)": qe.auc_safe(Lc["y_primary"], Lc["p"]),
                      **{f"C − B: {k}": v for k, v in prob_compare(Lc, "p_C", "p").items()},
                      **{f"C − OKX prior: {k}": v for k, v in prob_compare(Lc, "p_C", "prior_okx").items()},
                      **{f"B − OKX prior: {k}": v for k, v in prob_compare(Lc, "p", "prior_okx").items()}}
    else:
        PQC[c.key] = {"labelled events where C runs": len(Lc)}
PQ, PQC = pd.DataFrame(PQ).T, pd.DataFrame(PQC).T
display(Markdown("**B against the Binance training win rate** (all labelled OKX test events):"))
display(PQ.round(4))
display(Markdown("**C against B and against the OKX settled win rate** (labelled events of the windows where C runs):"))
display(PQC.round(4))

fig, axes = plt.subplots(1, len(M.CONFIGS), figsize=(15, 3.2), sharex=True, sharey=True)
for ax, c in zip(axes, M.CONFIGS):
    L = PC[c.key][PC[c.key]["y_primary"].notna()]
    q = pd.qcut(L["p"].rank(method="first"), 5, labels=False)
    g = L.groupby(q).agg(p=("p", "mean"), y=("y_primary", "mean"), n=("p", "size"))
    ax.plot([0, 1], [0, 1], color="#bdbdbd", lw=1, ls="--")
    ax.plot(g["p"], g["y"], "o-", color=COL["DxP_B"], ms=6, lw=1.5)
    ax.axhline(L["y_primary"].mean(), color=INK2, lw=0.8, ls=":")
    ax.set_title(f"{c.key} (n = {len(L)})"); ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8)
    ax.set_xlabel("mean p_B (quintile)")
axes[0].set_ylabel("realised win rate on OKX")
fig.suptitle("B's probabilities against realised OKX outcomes (dotted: overall OKX win rate; dashed: perfect calibration)", y=1.03)
fig.tight_layout(); plt.show()
""")

    # =================================================================================================================
    md(r"""
## 11. Economic value per strategy (capital-constrained, daily mark-to-market)

Policies on identical OKX events, the same capital (K = 7 units of 10,000 EUR per strategy), the same fills and the
same costs:

| policy | size of a signalled trade (before the budget) |
|---|---|
| `U` | 1 unit |
| `D` | inverse volatility `clip(vol_med / vol, 0.25, 4)`, divided by its training mean |
| `D×F (B)` | `D · 1[p_B ≥ p_be]`, divided by its training mean |
| `D×P (B)` | `D · (2Φ(z) − 1)` with `z = (p_B − p_be) / √(p_B(1 − p_B))`, 0 when `p_B ≤ p_be`, divided by its training mean |
| `D×F (C)`, `D×P (C)` | the same with `p_C` (B's constants: `p_be`, `vol_med`, normalisations) |
| `D×S` (diagnostic) | `D` with the strategy switched off in a window whose Binance training win rate is below `p_be` |

All constants come from the window's Binance training trades; sizes are capped at 10 units; the budget then scales
simultaneous entries pro rata. Sharpe = mean / sd of daily PnL × √365 on one common calendar for every strategy and
policy; drawdown, exposure (time-weighted entry notional) and turnover are in units of K. B versus A uses the full test
history; C versus B only the dates from the first window where C runs (positions opened earlier are identical in both).
""")

    code(r"""
CAL_START = UNIV.loc[UNIV["in_matched_comparison"], "window_start"].min().normalize()
CAL = pd.date_range(CAL_START, M.DATA_END - DAY, freq="D")
MONTHS = qe.month_labels(CAL)
YEARS = len(CAL) / 365.0
CLOSE_EUR = qe.daily_close_panel({a: OKX_EUR["1Dutc"][a] for a in EVAL}, CAL)
SCEN = list(M.OKX_FEE_SCENARIOS)
K1 = M.UNITS_PER_ASSET * len(EVAL)
POL = ["U", "D", "DxF_B", "DxP_B", "DxF_C", "DxP_C", "DxS"]
PAIRS_FULL = [("D", "U"), ("DxF_B", "D"), ("DxP_B", "DxF_B"), ("DxP_B", "D"), ("DxS", "D")]
PAIRS_C = [("DxP_C", "DxP_B"), ("DxF_C", "DxF_B"), ("DxP_C", "D"), ("DxP_B", "D")]


def requested(P, model):
    sb, sc = T.rule_sizes(P, CONSTS[model], "p"), T.rule_sizes(P, CONSTS[model], "p_C")
    return pd.DataFrame({"U": sb["U"], "D": sb["D"], "DxF_B": sb["DxF"], "DxP_B": sb["DxP"], "DxF_C": sc["DxF"],
                         "DxP_C": sc["DxP"], "DxS": sb["DxS"]})


def evaluate(key, P, req, budget, closes=CLOSE_EUR, scen=SCEN, c_start=None):
    book, alloc, daily = T.replay(P, req, closes, CAL, budget, scen)
    out = {"P": P, "req": req, "alloc": alloc, "daily": daily, "book": book, "budget": budget, "c_start": c_start,
           "stats": {}, "delta": {}}
    for s in scen:
        out["stats"][(s, "full")] = pd.DataFrame({PNAME[p]: T.portfolio_row(daily[(s, p)], alloc[p], req[p].to_numpy(), P, budget)
                                                  for p in req}).T
        ser = {p: daily[(s, p)] for p in req}
        bt = T.bootstrap(ser, MONTHS)
        out["delta"][(s, "full")] = pd.DataFrame([T.delta(ser, bt, a, b) for a, b in PAIRS_FULL if a in ser and b in ser]).set_index("comparison")
        out["boot", s, "full"] = bt
        if c_start is not None:
            i0 = CAL.get_loc(c_start.normalize()) if c_start.normalize() >= CAL[0] else 0
            serc = {p: daily[(s, p)][i0:] for p in req}
            btc = T.bootstrap(serc, qe.month_labels(CAL[i0:]))
            m = (P["decision_time"] >= c_start).to_numpy()
            out["stats"][(s, "C")] = pd.DataFrame({PNAME[p]: {**T.portfolio_row(serc[p], alloc[p][m], req[p].to_numpy()[m], P[m], budget)}
                                                   for p in ("D", "DxF_B", "DxP_B", "DxF_C", "DxP_C")}).T
            out["delta"][(s, "C")] = pd.DataFrame([T.delta(serc, btc, a, b) for a, b in PAIRS_C]).set_index("comparison")
            out["c_days"] = len(CAL) - i0
    return out


EVR = {}
for c in M.CONFIGS:
    P = PC[c.key]
    EVR[c.key] = evaluate(c.key, P, requested(P, c.model), K1, c_start=C_START[c.key])
STATCOLS = ["net return on K", "ann. return on K", "Sharpe", "max DD / K", "exposure / K", "turnover (x K / yr)",
            "signals", "accepted", "rejected", "cut by budget", "mean size (taken)"]


def show_config(key):
    r = EVR[key]
    display(Markdown(f"#### {M.CFG[key].label if key in M.CFG else key}: full test history ({len(CAL)} days, primary scenario)"))
    display(r["stats"][("primary", "full")].loc[[PNAME[p] for p in ("U", "D", "DxF_B", "DxP_B", "DxS")], STATCOLS].round(3))
    display(r["delta"][("primary", "full")].round(3))
    if ("primary", "C") in r["stats"]:
        display(Markdown(f"**C versus B** on the {r['c_days']} days from {r['c_start'].date()} (first window where C runs):"))
        display(r["stats"][("primary", "C")][STATCOLS].round(3))
        display(r["delta"][("primary", "C")].round(3))
    else:
        display(Markdown("**C never becomes eligible** for this configuration: no C comparison (counts in §7)."))


for k in M.MAIN:
    show_config(k)
""")

    code(r"""
def cum_chart(keys, title):
    fig, axes = plt.subplots(1, len(keys), figsize=(6.5 * len(keys), 3.6), squeeze=False)
    for ax, k in zip(axes[0], keys):
        r = EVR[k]
        K = r["budget"] * M.NOTIONAL
        ends = []
        for p in ("U", "D", "DxF_B", "DxP_B"):
            y = np.cumsum(r["daily"][("primary", p)]) / K
            ax.plot(CAL, y, color=COL[p], lw=2 if p == "DxP_B" else 1.6, label=PNAME[p])
            ends.append((y[-1], p))
        ends.sort()
        for j, (v, p) in enumerate(ends):                      # direct labels at the line ends, nudged apart
            ax.annotate(PNAME[p], (CAL[-1], v), xytext=(4, (j - 1.5) * 9), textcoords="offset points",
                        fontsize=8, color=INK, va="center")
        ax.axhline(0, color="#bdbdbd", lw=0.8)
        ax.set_title(f"{k}: cumulative PnL / K (primary costs)")
        ax.set_xlim(CAL[0], CAL[-1] + pd.Timedelta(days=110))
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(title, y=1.02); fig.tight_layout(); plt.show()


cum_chart(M.MAIN, "Main candidates on OKX: primary strategy (U, D) and the Binance-trained meta-model (D×F, D×P)")
""")

    # =================================================================================================================
    md(r"""
## 12. Where does a difference come from?

For every configuration (the main candidates are shown first; TIS and OBVOSC appear again in their own sections):

1. **Rejected versus accepted trades.** Did the trades B (or C) filtered out (`p < p_be`) actually have worse net
   outcomes? Mean net return per trade with a decision-month block bootstrap.
2. **Exposure and switching off.** Share of signals accepted per window, and the model-free diagnostic `D×S`: if
   switching the whole strategy off when its training trades lost money explains `D×F − D`, the filter is an on/off
   switch, not trade selection.
3. **Random-filter null.** B's probabilities shuffled among the events of each window (same windows, same size
   distribution, same exposure profile): how often does a random assignment do as well as `D×P(B) − D`?
4. **One asset, one period.** `D×P(B) − D` with each asset and each test window removed in turn, and the share of the
   PnL gap earned in each calendar year.
5. **Matched versus OKX-only events.** Probability quality and the replayed `D×P(B) − D` on each subset.
6. **Binance reference.** The same models on the Binance trades of the same seven assets over the same dates, with
   Binance costs and Binance closes: does the meta-model add value on its home venue in this period at all?
""")

    code(r"""
DRV = {}
for c in M.CONFIGS:
    r, P = EVR[c.key], EVR[c.key]["P"]
    d = {}
    closed = P["y_primary"].notna()
    for who, col, mask in (("B", "p", np.ones(len(P), bool)), ("C", "p_C", P["c_eligible"].to_numpy())):
        sub = P[closed & mask]
        if not len(sub):
            continue
        acc = sub[col] >= sub["p_be"]
        rej_mean = sub.loc[~acc, "net_primary"].mean() if (~acc).any() else np.nan
        x = np.where(~acc, sub["net_primary"] - sub.loc[acc, "net_primary"].mean(), np.nan)
        # difference of means (rejected − accepted) with a decision-month bootstrap of both groups together
        bi = pd.factorize(sub["decision_month"])[0]; nb = bi.max() + 1
        rng = np.random.default_rng(M.SEED); diffs = []
        sa = np.bincount(bi, weights=sub["net_primary"] * acc, minlength=nb); na = np.bincount(bi, weights=acc.astype(float), minlength=nb)
        sr = np.bincount(bi, weights=sub["net_primary"] * ~acc, minlength=nb); nr = np.bincount(bi, weights=(~acc).astype(float), minlength=nb)
        for _ in range(M.N_BOOT):
            ix = rng.integers(0, nb, nb)
            if na[ix].sum() > 0 and nr[ix].sum() > 0:
                diffs.append(sr[ix].sum() / nr[ix].sum() - sa[ix].sum() / na[ix].sum())
        diffs = np.array(diffs)
        d[who] = {"labelled events": len(sub), "accepted": int(acc.sum()), "rejected": int((~acc).sum()),
                  "mean net accepted (bps)": 1e4 * sub.loc[acc, "net_primary"].mean(),
                  "mean net rejected (bps)": 1e4 * rej_mean,
                  "win rate accepted": sub.loc[acc, "y_primary"].mean(), "win rate rejected": sub.loc[~acc, "y_primary"].mean() if (~acc).any() else np.nan,
                  "rejected − accepted (bps)": 1e4 * (rej_mean - sub.loc[acc, "net_primary"].mean()) if (~acc).any() and acc.any() else np.nan,
                  "CI low (bps)": 1e4 * np.quantile(diffs, 0.025) if len(diffs) else np.nan,
                  "CI high (bps)": 1e4 * np.quantile(diffs, 0.975) if len(diffs) else np.nan}
    DRV[(c.key, "accept")] = d
    # 2. acceptance and switch per window
    w = P.groupby("window").apply(lambda g: pd.Series({
        "events": len(g), "accepted by B": (g["p"] >= g["p_be"]).mean(),
        "accepted by C": (g["p_C"] >= g["p_be"]).mean() if g["c_eligible"].any() else np.nan,
        "training win rate": CONSTS[c.model][(c.model, g.name)].prior, "p_be": CONSTS[c.model][(c.model, g.name)].p_be,
        "strategy on (D×S)": CONSTS[c.model][(c.model, g.name)].prior >= CONSTS[c.model][(c.model, g.name)].p_be,
        "mean requested D×P(B)": r["req"].loc[g.index, "DxP_B"].mean(), "mean requested D": r["req"].loc[g.index, "D"].mean()}))
    DRV[(c.key, "windows")] = w
    # 3. random-filter null
    obs, null = T.permutation_null(P, CONSTS[c.model], r["book"], K1, "primary")
    DRV[(c.key, "perm")] = {"observed D×P(B) − D": obs, "null mean": null.mean(), "null 2.5 %": np.quantile(null, 0.025),
                            "null 97.5 %": np.quantile(null, 0.975), "P(null ≥ observed)": float((null >= obs).mean())}
    # 4. one asset / one window / years
    DRV[(c.key, "loao")] = T.leave_one_out(P, r["req"], CLOSE_EUR, CAL, K1, "primary", by="asset")
    DRV[(c.key, "lowo")] = T.leave_one_out(P.assign(fold=P["fold"]), r["req"], CLOSE_EUR, CAL, K1, "primary", by="fold")
    gap = pd.Series(r["daily"][("primary", "DxP_B")] - r["daily"][("primary", "D")], index=CAL)
    DRV[(c.key, "years")] = (gap.groupby(gap.index.year).sum() / M.NOTIONAL).rename("PnL gap D×P(B) − D (units)")
    # 5. matched vs OKX-only
    mrows = {}
    for name, msk in (("matched", P["matched_binance_same_bar"]), ("OKX-only", ~P["matched_binance_same_bar"])):
        msk = msk.to_numpy()
        sub = P[msk].reset_index(drop=True)
        Ls = sub[sub["y_primary"].notna()]
        _, _, dd = T.replay(sub, r["req"].loc[msk].reset_index(drop=True)[["D", "DxP_B"]], CLOSE_EUR, CAL, K1, ["primary"])
        mrows[name] = {"events": len(sub), "win rate": Ls["y_primary"].mean(), "mean p_B": Ls["p"].mean(),
                       "AUC B": qe.auc_safe(Ls["y_primary"], Ls["p"]) if len(Ls) else np.nan,
                       "Δ log loss B − prior": (T.log_loss(Ls["p"], Ls["y_primary"]) - T.log_loss(Ls["prior"], Ls["y_primary"])).mean() if len(Ls) else np.nan,
                       "accepted by B": (sub["p"] >= sub["p_be"]).mean(), "mean net (bps)": 1e4 * Ls["net_primary"].mean(),
                       "Sharpe D (subset)": T.sharpe(dd[("primary", "D")]), "Sharpe D×P(B) (subset)": T.sharpe(dd[("primary", "DxP_B")])}
    DRV[(c.key, "matched")] = pd.DataFrame(mrows).T

# 6. Binance reference: same models, same assets and dates, Binance trades / costs / closes
CLOSE_BIN = qe.daily_close_panel({a: BB["1d"][a] for a in EVAL}, CAL)
BREF = {}
for m in RES:
    key = next(c.key for c in M.CONFIGS if c.model == m)
    P = PRED[m][PRED[m]["venue"].eq("Binance") & PRED[m]["asset"].isin(EVAL)].copy()
    wins = UNIV[UNIV["config"] == key].set_index("asset")
    keep = [(r_.entry_time >= wins.loc[r_.asset, "window_start"]) & (r_.entry_time < wins.loc[r_.asset, "window_end"]) for r_ in P.itertuples()]
    P = P[np.array(keep, bool)].sort_values(["decision_time", "asset"]).reset_index(drop=True)
    P["p_C"] = P["p"]
    req = requested(P, m)[["U", "D", "DxF_B", "DxP_B"]]
    book, alloc, daily = T.replay(P, req, CLOSE_BIN, CAL, K1, ["binance"])
    ser = {p: daily[("binance", p)] for p in req}
    bt = T.bootstrap(ser, MONTHS)
    L = P[P["y_binance"].notna()]
    BREF[m] = {"Binance trades (7 assets, same windows)": len(P), "win rate": L["y_binance"].mean(),
               "AUC B": qe.auc_safe(L["y_binance"], L["p"]),
               "Δ log loss B − prior": (T.log_loss(L["p"], L["y_binance"]) - T.log_loss(L["prior"], L["y_binance"])).mean(),
               **{f"Sharpe {PNAME[p]}": T.sharpe(ser[p]) for p in req},
               "D×P − D": T.fmt_delta(T.delta(ser, bt, "DxP_B", "D")), "verdict": T.delta(ser, bt, "DxP_B", "D")["verdict"],
               "D×F − D": T.fmt_delta(T.delta(ser, bt, "DxF_B", "D"))}
BREF = pd.DataFrame(BREF).T


def show_drivers(key):
    display(Markdown(f"#### {key}"))
    display(Markdown("**1. Rejected versus accepted trades** (labelled events; mean net return per trade, primary costs):"))
    display(pd.DataFrame(DRV[(key, "accept")]).T.round(3))
    display(Markdown("**2. Acceptance per window and the strategy-level switch:**"))
    display(DRV[(key, "windows")].round(3))
    display(Markdown("**3. Random-filter null** (1 000 shuffles of p within windows):"))
    display(pd.Series(DRV[(key, "perm")]).to_frame("value").round(3).T)
    display(Markdown("**4. Leave one asset / one window out** (Δ Sharpe D×P(B) − D), and the PnL gap by calendar year:"))
    lo = DRV[(key, "loao")].set_index("asset")["Δ Sharpe"].round(3).to_frame("without asset").T
    lw = DRV[(key, "lowo")].set_index("fold")["Δ Sharpe"].round(3).to_frame("without fold").T
    display(lo); display(lw); display(DRV[(key, "years")].round(3).to_frame().T)
    display(Markdown("**5. Matched versus OKX-only events:**"))
    display(DRV[(key, "matched")].round(3))


for k in M.MAIN:
    show_drivers(k)
display(Markdown("**6. Binance reference** — the same models on Binance trades of the seven assets over the matched windows "
                 "(Binance costs and closes, same capital rule):"))
display(BREF.round(3))
""")

    # =================================================================================================================
    md(r"""
## 13. TIS: signals from the EUR book or from the USDT book?

Both runs execute on the EUR book of the same seven assets over the same matched windows and calendar, and are scored by
the same TIS model. The table puts the two side by side; the last rows give the paired difference of the meta-model's
contribution between the two signal sources, `(D×P − D)[USDT] − (D×P − D)[EUR]`, and of the primary strategy itself,
from the same month draws.
""")

    code(r"""
for k in ("TIS-E", "TIS-U"):
    show_config(k)
bt_e, bt_u = EVR["TIS-E"]["boot", "primary", "full"], EVR["TIS-U"]["boot", "primary", "full"]
de, du = EVR["TIS-E"]["daily"], EVR["TIS-U"]["daily"]


def did(a, b):
    est = (T.sharpe(du[("primary", a)]) - T.sharpe(du[("primary", b)])) - (T.sharpe(de[("primary", a)]) - T.sharpe(de[("primary", b)]))
    d = (bt_u[a] - bt_u[b]) - (bt_e[a] - bt_e[b]); d = d[np.isfinite(d)]
    return est, np.quantile(d, 0.025), np.quantile(d, 0.975)


rows = {}
for k in ("TIS-E", "TIS-U"):
    r = EVR[k]; st = r["stats"][("primary", "full")]; dl = r["delta"][("primary", "full")]
    rows[k] = {"events": len(r["P"]), "matched share": r["P"]["matched_binance_same_bar"].mean(),
               "win rate": PQ.loc[k, "win rate (OKX, primary)"], "AUC B": PQ.loc[k, "AUC B"],
               "Δ log loss B − prior": PQ.loc[k, "Δ log loss"],
               "Sharpe U": st.loc["U", "Sharpe"], "Sharpe D": st.loc["D", "Sharpe"], "Sharpe D×P (B)": st.loc["D×P (B)", "Sharpe"],
               "D×P(B) − D": T.fmt_delta(dl.loc["DxP_B − D"]), "verdict": dl.loc["DxP_B − D", "verdict"],
               "D×F(B) − D": T.fmt_delta(dl.loc["DxF_B − D"]),
               "C − B (D×P, C dates)": T.fmt_delta(r["delta"][("primary", "C")].loc["DxP_C − DxP_B"]) if ("primary", "C") in r["delta"] else "C not eligible"}
TIS_TAB = pd.DataFrame(rows).T
display(TIS_TAB)
TIS_DID = {"(D×P(B) − D)[USDT] − (D×P(B) − D)[EUR]": did("DxP_B", "D"), "(D×F(B) − D)[USDT] − [EUR]": did("DxF_B", "D")}
est = T.sharpe(du[("primary", "U")]) - T.sharpe(de[("primary", "U")])
d = bt_u["U"] - bt_e["U"]; d = d[np.isfinite(d)]
TIS_DID["U[USDT] − U[EUR] (primary strategy)"] = (est, np.quantile(d, 0.025), np.quantile(d, 0.975))
display(pd.DataFrame(TIS_DID, index=["Δ", "CI low", "CI high"]).T.round(3))
for k in ("TIS-E", "TIS-U"):
    show_drivers(k)
""")

    md(r"""
## 14. OBV oscillator, 1d (separate exploratory experiment)

OBVOSC's entries are built from volume, so they differ between venues even where prices agree: the transfer study found
8 % of its EUR-book entry signals on the same bar as Binance's, and here only 17 % of its executed OKX trades have a
same-bar Binance twin (§7). The Binance-trained model therefore sees a largely different event population on OKX. Its
result is kept out of the main decision.
""")

    code(r"""
show_config("OBVOSC")
show_drivers("OBVOSC")
""")

    # =================================================================================================================
    md(r"""
## 15. Donchian and RSI together under one capital budget

One portfolio, K = 14 units (7 per strategy, decided in advance), entry notional ≤ K, entries at the same instant
across both strategies and all assets scaled by one common factor (the portfolio-validation notebook's allocation
rule), fixed capital, daily mark-to-market on the EUR books. Each strategy keeps its own model and constants. TIS and
OBVOSC are not added, so that adding a strategy cannot be mistaken for a benefit of meta-labeling. C runs here only
from the first window where it runs for **both** strategies.
""")

    code(r"""
PCOMB = pd.concat([PC[k].assign(config=k) for k in M.COMBINED], ignore_index=True)
RCOMB = pd.concat([EVR[k]["req"] for k in M.COMBINED], ignore_index=True)
cs = [C_START[k] for k in M.COMBINED]
C_START["DONCHIAN+RSI"] = max(cs) if all(x is not None for x in cs) else None
EVR["DONCHIAN+RSI"] = evaluate("DONCHIAN+RSI", PCOMB, RCOMB, K1 * len(M.COMBINED), c_start=C_START["DONCHIAN+RSI"])
show_config("DONCHIAN+RSI")
r = EVR["DONCHIAN+RSI"]
share = {p: {k: float(r["alloc"][p][PCOMB["config"].eq(k).to_numpy()].sum() * M.NOTIONAL) for k in M.COMBINED} for p in ("U", "D", "DxP_B")}
display(Markdown("**Allocated entry notional by strategy** (EUR, over the test history):"))
display(pd.DataFrame(share).round(0))
cum_chart(["DONCHIAN+RSI"], "Donchian + RSI, one shared budget")
""")

    # =================================================================================================================
    md(r"""
## 16. Fee stress: 35 bps per fill, same decisions

The positions of every policy are exactly those of the primary scenario (same probabilities, same filters, same
sizes, same budget cuts); only the OKX fee changes from 10 to 35 bps per fill (book costs unchanged).
""")

    code(r"""
rows = []
for k in [c.key for c in M.CONFIGS] + ["DONCHIAN+RSI"]:
    r = EVR[k]
    stp, sts = r["stats"][("primary", "full")], r["stats"][("stress", "full")]
    ds = r["delta"][("stress", "full")]
    row = {"configuration": k, **{f"Sharpe {PNAME[p]} @10": stp.loc[PNAME[p], "Sharpe"] for p in ("U", "D", "DxP_B")},
           **{f"Sharpe {PNAME[p]} @35": sts.loc[PNAME[p], "Sharpe"] for p in ("U", "D", "DxF_B", "DxP_B")},
           "D×P(B) − D @35": T.fmt_delta(ds.loc["DxP_B − D"]), "verdict @35": ds.loc["DxP_B − D", "verdict"],
           "D×F(B) − D @35": T.fmt_delta(ds.loc["DxF_B − D"]), "D − U @35": T.fmt_delta(ds.loc["D − U"])}
    if ("stress", "C") in r["delta"]:
        row["D×P(C) − D×P(B) @35 (C dates)"] = T.fmt_delta(r["delta"][("stress", "C")].loc["DxP_C − DxP_B"])
    rows.append(row)
STRESS = pd.DataFrame(rows).set_index("configuration")
display(STRESS.round(3))
""")

    # =================================================================================================================
    md(r"""
## 17. Out-of-sample predictions artifact

`okx_meta_label_oos_predictions.csv`: one row per OKX test event (every configuration), with the strategy, signal and
execution instruments, the fold (walk-forward window), all four timestamps, B's probability with its Binance training
win rate and break-even threshold, whether C ran and its probability, the requested and the budget-allocated size of
every policy in the per-strategy portfolio, the gross return, the fee and book cost of each fill in both scenarios,
the net return and the label.
""")

    code(r"""
out = []
for c in M.CONFIGS:
    r = EVR[c.key]; P = r["P"]
    o = pd.DataFrame({"configuration": c.key, "role": c.role, "strategy": c.strategy, "model": c.model, "asset": P["asset"],
                      "seen_on_binance": P["asset"].isin(M.TRAIN_ASSETS), "signal_instrument": "OKX " + P["signal_instrument"],
                      "execution_instrument": "OKX " + P["execution_instrument"], "fold": P["fold"],
                      "fold_start": P["window"].dt.date, "decision_time": P["decision_time"], "entry_time": P["entry_time"],
                      "exit_decision_time": P["exit_decision_time"], "exit_time": P["exit_time"], "label_time": P["label_time"],
                      "trade_status": P["trade_status"], "matched_binance_same_bar": P["matched_binance_same_bar"],
                      "binance_training_win_rate": P["prior"], "p_be": P["p_be"], "p_B": P["p"], "c_eligible": P["c_eligible"],
                      "p_C": np.where(P["c_eligible"], P["p_C"], np.nan), "okx_settled_win_rate": P["prior_okx"]})
    for p in POL:
        o[f"req_{p}"] = r["req"][p].to_numpy()
        o[f"alloc_{p}"] = r["alloc"][p]
    o["gross_return"] = P["gross_return"].to_numpy()
    o["book_cost_entry_bps"], o["book_cost_exit_bps"] = P["book_in_bps"].to_numpy(), P["book_out_bps"].to_numpy()
    for s, fee in M.OKX_FEE_SCENARIOS.items():
        o[f"fee_{s}_bps"] = fee
        o[f"net_{s}"], o[f"y_{s}"] = P[f"net_{s}"].to_numpy(), P[f"y_{s}"].to_numpy()
    o["cost_assumption"] = P["cost_assumption"].to_numpy()
    out.append(o)
OOS = pd.concat(out, ignore_index=True)
OOS.to_csv(M.PREDICTIONS_OUT, index=False, float_format="%.6g")
print(f"{len(OOS)} rows x {OOS.shape[1]} columns -> {M.PREDICTIONS_OUT.name} ({M.PREDICTIONS_OUT.stat().st_size / 1e3:.0f} kB)")
display(OOS.groupby("configuration", sort=False).agg(events=("p_B", "size"), folds=("fold", "nunique"),
                                                     c_eligible=("c_eligible", "sum"), labelled=("y_primary", "count")))
""")

    # =================================================================================================================
    md(r"""
## 18. Decision rows (computed with the rule frozen in §3)

One row per configuration and one for the Donchian + RSI portfolio. *B adds value* requires `D×P(B) − D` to be an
improvement in the primary scenario (interval above 0), positive under the fee stress, and B's log loss not above the
training win rate. *C preferred* requires both a trading improvement over B and a lower log loss than B on the dates
where C runs. The forward-power column is the number of years of new data a paired forward comparison would need to
detect a true `D×P − D` of +0.20 Sharpe with 80 % power at the 5 % level, from this study's bootstrap spread.
""")

    code(r"""
IMPROVE, WORSE = {"improvement", "material improvement"}, {"deterioration", "material deterioration"}
DEC = []
for k in [c.key for c in M.CONFIGS] + ["DONCHIAN+RSI"]:
    r = EVR[k]
    keys = list(M.COMBINED) if k == "DONCHIAN+RSI" else [k]
    L = pd.concat([PC[x][PC[x]["y_primary"].notna()] for x in keys])
    dll = prob_compare(L, "p", "prior")
    dp, df_, dfp, du = (r["delta"][("primary", "full")].loc[x] for x in ("DxP_B − D", "DxF_B − D", "DxP_B − DxF_B", "D − U"))
    dps = r["delta"][("stress", "full")].loc["DxP_B − D"]
    bt = r["boot", "primary", "full"]
    dd = bt["DxP_B"] - bt["D"]; dd = dd[np.isfinite(dd)]
    sd1 = dd.std() * np.sqrt(YEARS)
    b_ok = dp["verdict"] in IMPROVE and dps["Δ Sharpe"] > 0 and dll["Δ log loss"] <= 0
    row = {"configuration": k, "role": M.CFG[k].role if k in M.CFG else "main (portfolio)",
           "test events": len(r["P"]), "labelled": len(L),
           "Sharpe U": r["stats"][("primary", "full")].loc["U", "Sharpe"], "Sharpe D": r["stats"][("primary", "full")].loc["D", "Sharpe"],
           "Sharpe D×P (B)": r["stats"][("primary", "full")].loc["D×P (B)", "Sharpe"],
           "D×P(B) − D": T.fmt_delta(dp), "verdict": dp["verdict"], "D×F(B) − D": T.fmt_delta(df_),
           "D×P(B) − D×F(B)": T.fmt_delta(dfp), "D − U": T.fmt_delta(du), "D×P(B) − D @35": T.fmt_delta(dps),
           "Δ log loss B − prior": f"{dll['Δ log loss']:+.4f} [{dll['LL CI low']:+.4f}, {dll['LL CI high']:+.4f}]",
           "Δ Brier B − prior": f"{dll['Δ Brier']:+.4f} [{dll['Brier CI low']:+.4f}, {dll['Brier CI high']:+.4f}]",
           "B adds value": b_ok}
    c_ok = False
    if ("primary", "C") in r["delta"]:
        dc = r["delta"][("primary", "C")]
        Lc = L[L["c_eligible"]]
        pcb = prob_compare(Lc, "p_C", "p") if len(Lc) and Lc["y_primary"].nunique() == 2 else None
        row["C runs from"] = str(r["c_start"].date())
        row["D×P(C) − D×P(B) (C dates)"] = T.fmt_delta(dc.loc["DxP_C − DxP_B"])
        row["Δ log loss C − B"] = f"{pcb['Δ log loss']:+.4f} [{pcb['LL CI low']:+.4f}, {pcb['LL CI high']:+.4f}]" if pcb else "n/a"
        c_ok = (dc.loc["DxP_C − DxP_B", "verdict"] in IMPROVE) and pcb is not None and pcb["LL CI high"] < 0
    else:
        row["C runs from"] = "never (too few settled events)"
    row["C preferred"] = c_ok
    too_thin = dp["CI low"] < -M.MARGIN and dp["CI high"] > M.MARGIN
    row["too thin (±0.10)"] = too_thin
    row["years for ±0.10 half-width"] = T.years_for_halfwidth(dp["CI low"], dp["CI high"], YEARS)
    row["forward years for 80 % power at +0.20"] = ((1.96 + 0.84) * sd1 / 0.20) ** 2
    sizing = "U" if du["verdict"] in WORSE else "D"
    if c_ok:
        rec = f"freeze C (local calibration) with D×P; run {sizing} beside it"
    elif b_ok:
        rec = f"freeze B (frozen Binance model) with D×P; run {sizing} beside it"
    elif dp["verdict"] in WORSE:
        rec = f"carry the primary strategy without a meta-model ({sizing}); drop the meta-model"
    else:
        rec = f"carry the primary strategy without a meta-model ({sizing}); the frozen B may run only in shadow"
    row["recommendation (rule of §3)"] = rec
    DEC.append(row)
DEC = pd.DataFrame(DEC).set_index("configuration")
display(DEC.T)

decision = {"study": "binance_okx_meta_label_transfer", "notebook": "research/primary_strategie/binance_okx_meta_label_transfer.ipynb",
            "created_utc": str(pd.Timestamp.now(tz="UTC").floor("s")), "data_end_exclusive": str(M.DATA_END),
            "protocol_sha256": hashlib.sha256(cfg_src).hexdigest()[:16], "amendments": M.AMENDMENTS,
            "evaluation_assets": EVAL, "not_evaluated": {a: "no matched window" for a in NOT_EVAL},
            "training_universe_binance": list(M.TRAIN_ASSETS), "walk_forward": [[str(a.date()), str(b.date())] for a, b in WINDOWS],
            "calendar": [str(CAL[0].date()), str(CAL[-1].date())], "budget_units": {"per_strategy": K1, "donchian_rsi": 2 * K1},
            "cost_scenarios": {"primary": "OKX fee 10 bps + hour-matched EUR book cost", "stress": "OKX fee 35 bps + same book cost",
                               "binance_training": "10 bps + current Binance book cost"},
            "calibration_rule": {"min_events": M.CAL_MIN_EVENTS, "min_per_class": M.CAL_MIN_PER_CLASS},
            "decision_rule": M.DECISION_RULE, "predictions_file": M.PREDICTIONS_OUT.name,
            "decisions": json.loads(DEC.reset_index().to_json(orient="records"))}
M.DECISION_OUT.write_text(json.dumps(decision, indent=1, default=str))
print("decision artifact ->", M.DECISION_OUT.name, f"| total runtime {(time.time() - T0) / 60:.1f} min")
""")

    narrative = HERE / "meta_transfer_narrative.md"
    if narrative.exists():
        for block in narrative.read_text().split("\n<!-- cell -->\n"):
            if block.strip():
                md(block)
