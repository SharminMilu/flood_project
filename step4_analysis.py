"""Step 4 - statistics, the relief analysis and figures for one seed.

  1. IoU per held-out event and per water type (M1-M5)
  2. Paired comparisons, each isolating one component: wins over 11 events,
     exact Wilcoxon signed-rank p, 95% bootstrap CI (test chips resampled
     within each event)
  3. Spatial premise: Moran's I of the M1 error map on every chip
  4. Relief: Spearman across events and chips; pooled IoU by relief bin with
     bootstrap CIs; the same comparison inside single events; a regression of
     the per-chip gain on relief controlling for water fraction, permanent-water
     fraction and event
  5. Relief gate: M5 on chips with relief >= tau, M2 elsewhere, with tau either
     learned leave-one-event-out or fixed a priori at the GLO-30 accuracy (4 m)
Writes results/seed<s>/*.csv and *.png and prints every table.

Usage: python step4_analysis.py [seed]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, wilcoxon

from floodmap.data import EVENTS, ROOT, WORK, load_event
from floodmap.metrics import iou, load_counts

METHODS = ["M1", "M2", "M3", "M4", "M5"]
PAIRS = [("M2", "M1", "neighbour smoothing"), ("M3", "M1", "elevation as a feature"),
         ("M4", "M3", "smoothing on top of elevation"), ("M5", "M2", "flow structure vs smoothing"),
         ("M5", "M1", "contour tree vs baseline")]
BINS = [0, 2, 3, 4, 5, 7, 10, 15, 25, 50, np.inf]
SPEC_TAU = 4.0  # GLO-30 absolute vertical accuracy, < 4 m LE90 (product handbook)
N_BOOT = 2000
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e1"


def pooled(c):
    return iou(*c.sum(0)) if len(c) else np.nan


def counts_array(df, method, water, event=None):
    """(n_chips, 3) tp/fp/fn in chip order for one method and water type."""
    q = df[(df.method == method) & (df.type == water)]
    if event is not None:
        q = q[q.event == event]
    return q.sort_values(["event", "chip"])[["tp", "fp", "fn"]].to_numpy()


# --------------------------------------------------------------- Moran's I
def morans_i(err, valid, n_perm, rng):
    """Global Moran's I of a 0/1 error map, binary weights on the 8 grid
    neighbours among valid pixels, one-sided permutation p-value."""
    e = err[valid].astype(np.float64)
    if e.min() == e.max():
        return np.nan, np.nan
    h, w = valid.shape
    pos = np.full(h * w, -1)
    idx = np.flatnonzero(valid)
    pos[idx] = np.arange(idx.size)
    r, c = np.divmod(idx, w)
    a, b = [], []
    for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):  # each undirected pair once
        r2, c2 = r + dr, c + dc
        ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        j = np.full(idx.size, -1)
        j[ok] = pos[r2[ok] * w + c2[ok]]
        a.append(np.flatnonzero(j >= 0))
        b.append(j[j >= 0])
    a, b = np.concatenate(a), np.concatenate(b)
    scale = e.size / (2.0 * a.size)  # n / S0, S0 = number of ordered neighbour pairs

    def stat(x):
        z = x - x.mean()
        return scale * 2.0 * np.dot(z[a], z[b]) / np.dot(z, z)

    obs = stat(e)
    exceed = sum(stat(rng.permutation(e)) >= obs for _ in range(n_perm))
    return obs, (exceed + 1) / (n_perm + 1)


def moran_event(job):
    event, seed = job
    d = load_event(event)
    p = np.load(os.path.join(WORK, "probs", f"seed{seed}", f"{event}.npz"))["test_radar"]
    rng = np.random.default_rng(EVENTS.index(event))
    rows = []
    for i in range(len(d["chips"])):
        v = d["valid"][i]
        if not v.any():
            continue
        pred = v & (np.nan_to_num(p[i], nan=0.0) >= 0.5)
        stat, pval = morans_i(pred != (d["label"][i] == 1), v, 999, rng)
        rows.append(dict(event=event, chip=d["chips"][i], moran_i=stat, p=pval))
    return rows


# ------------------------------------------------------------------- main
def main(seed):
    out = os.path.join(ROOT, "results", f"seed{seed}")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    df = load_counts(seed, METHODS)
    info = pd.read_csv(os.path.join(WORK, "chip_info.csv"))
    rng = np.random.default_rng(seed)

    def show(name, t, digits=3):
        print(f"\n=== {name} ===")
        print(t.round(digits).to_string(index=False))
        t.to_csv(os.path.join(out, name.split(":")[0].replace(" ", "_").lower() + ".csv"), index=False)

    # 1. IoU per event --------------------------------------------------------
    cnt = {(m, t, ev): counts_array(df, m, t, ev) for m in METHODS for t in ("AW", "FW") for ev in EVENTS}
    ev_iou = {(m, t): np.array([pooled(cnt[m, t, ev]) for ev in EVENTS]) for m in METHODS for t in ("AW", "FW")}
    relief_med = info.groupby("event").relief.median().reindex(EVENTS).to_numpy()
    t1 = pd.DataFrame({"Event": EVENTS, "Median relief (m)": relief_med,
                       **{m: ev_iou[m, "AW"] for m in METHODS}})
    t1.loc[len(t1)] = ["Mean of 11", np.nan, *[ev_iou[m, "AW"].mean() for m in METHODS]]
    show("T1 iou by event: all water, pooled per event", t1)
    rows = []
    for m in METHODS:
        for t in ("AW", "FW"):
            c = [cnt[m, t, ev] for ev in EVENTS]
            pc = [np.nanmean([iou(*r) if r.sum() else np.nan for r in x]) for x in c]
            tot = [x.sum(0) for x in c]
            rows.append({"Method": m, "Water": t, "IoU (mean of events)": ev_iou[m, t].mean(),
                         "Omission": np.mean([x[2] / (x[0] + x[2]) for x in tot]),
                         "Commission": np.mean([x[1] / (x[0] + x[1]) for x in tot]),
                         "Per-chip IoU (mean of events)": np.mean(pc)})
    show("T2 metrics by water type", pd.DataFrame(rows))

    # 2. Paired comparisons -----------------------------------------------------
    rows = []
    for a, b, what in PAIRS:
        for t in ("AW", "FW"):
            diff = ev_iou[a, t] - ev_iou[b, t]
            boots = np.empty(N_BOOT)
            for k in range(N_BOOT):
                ds = []
                for ev in EVENTS:
                    ca, cb = cnt[a, t, ev], cnt[b, t, ev]
                    ix = rng.integers(0, len(ca), len(ca))
                    ds.append(pooled(ca[ix]) - pooled(cb[ix]))
                boots[k] = np.nanmean(ds)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append({"Comparison": f"{a} vs {b}", "Isolates": what, "Water": t,
                         "Wins of 11": int((diff > 0).sum()), "Mean dIoU": diff.mean(),
                         "CI low": lo, "CI high": hi, "Wilcoxon p": wilcoxon(diff).pvalue})
    show("T3 paired comparisons", pd.DataFrame(rows))

    # 3. Moran's I --------------------------------------------------------------
    with ProcessPoolExecutor(11) as pool:
        mo = pd.DataFrame([r for rows_ in pool.map(moran_event, [(ev, seed) for ev in EVENTS]) for r in rows_])
    mo.to_csv(os.path.join(out, "moran_per_chip.csv"), index=False)
    t4 = mo.groupby("event").agg(chips=("moran_i", "size"), tested=("moran_i", lambda s: s.notna().sum()),
                                 mean_I=("moran_i", "mean"), min_I=("moran_i", "min"),
                                 significant=("p", lambda s: int((s <= 0.05).sum()))).reindex(EVENTS).reset_index()
    show("T4 morans i of m1 errors", t4)

    # 4. Relief -------------------------------------------------------------------
    aw = df[df.type == "AW"].merge(info, on=["event", "chip"])
    aw["iou"] = [iou(a, b, c) if a + b + c else np.nan for a, b, c in zip(aw.tp, aw.fp, aw.fn)]
    chips = aw.pivot_table(index=["event", "chip", "relief", "water_frac", "perm_frac"],
                           columns="method", values="iou").reset_index()
    rows = []
    for a, b in (("M3", "M1"), ("M5", "M2"), ("M5", "M1")):
        g = chips.dropna(subset=["relief", a, b])
        rc, pc_ = spearmanr(g.relief, g[a] - g[b])
        re_, pe = spearmanr(relief_med, ev_iou[a, "AW"] - ev_iou[b, "AW"])
        rows.append({"Gain": f"{a} - {b}", "Chips": len(g), "rho (chips)": rc, "p (chips)": pc_,
                     "rho (11 events)": re_, "p (events)": pe})
    show("T5 spearman relief vs gain", pd.DataFrame(rows))

    allc = {m: np.concatenate([cnt[m, "AW", ev] for ev in EVENTS]) for m in METHODS}
    rel = info.sort_values(["event", "chip"]).relief.to_numpy()
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        k = np.flatnonzero((rel >= lo) & (rel < hi))
        b5, b2 = allc["M5"][k], allc["M2"][k]
        boots = []
        for _ in range(N_BOOT):
            ix = rng.integers(0, len(k), len(k))
            boots.append(pooled(b5[ix]) - pooled(b2[ix]))
        evs = info.sort_values(["event", "chip"]).event.to_numpy()[k]
        top = pd.Series(evs).value_counts()
        rows.append({"Relief bin (m)": f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}",
                     "Chips": len(k), "Events": top.size,
                     "Largest event share": f"{top.index[0]} {100 * top.iloc[0] / len(k):.0f}%",
                     **{m: pooled(allc[m][k]) for m in METHODS},
                     "M5-M2": pooled(b5) - pooled(b2),
                     "CI low": np.percentile(boots, 2.5), "CI high": np.percentile(boots, 97.5)})
    bins = pd.DataFrame(rows)
    show("T6 iou by relief bin", bins)

    # within single events: flat (< 5 m) vs steeper chips of the same flood
    rows = []
    for ev in EVENTS:
        r = info[info.event == ev].sort_values("chip").relief.to_numpy()
        c5, c2 = cnt["M5", "AW", ev], cnt["M2", "AW", ev]
        flat, steep = r < 5, r >= 5
        if flat.sum() >= 3 and steep.sum() >= 3:
            rows.append({"Event": ev, "Flat chips": int(flat.sum()), "Steep chips": int(steep.sum()),
                         "M5-M2 flat": pooled(c5[flat]) - pooled(c2[flat]),
                         "M5-M2 steep": pooled(c5[steep]) - pooled(c2[steep])})
    show("T7 within event flat vs steep", pd.DataFrame(rows))

    g = chips.dropna(subset=["relief", "M5", "M2"]).copy()
    g["gain"] = g.M5 - g.M2
    g["log_relief"] = np.log10(g.relief.clip(lower=0.5))
    rows = []
    mixed = smf.mixedlm("gain ~ log_relief + water_frac + perm_frac", g, groups=g.event).fit()
    fixed = smf.ols("gain ~ log_relief + water_frac + perm_frac + C(event)", g).fit()
    for name, fit_ in (("mixed model, random event intercept", mixed), ("OLS, event fixed effects", fixed)):
        for term in ("log_relief", "water_frac", "perm_frac"):
            rows.append({"Model": name, "Term": term, "Coefficient": fit_.params[term],
                         "SE": fit_.bse[term], "p": fit_.pvalues[term]})
    show("T8 regression of chip gain M5-M2", pd.DataFrame(rows), 4)

    # 5. Relief gate --------------------------------------------------------------
    ev_rel = {ev: info[info.event == ev].sort_values("chip").relief.fillna(0).to_numpy() for ev in EVENTS}

    def gated(ev, tau, t="AW"):
        steep = ev_rel[ev] >= tau
        return np.where(steep[:, None], cnt["M5", t, ev], cnt["M2", t, ev])

    taus = np.arange(0, 20.01, 0.25)
    rows = []
    for ev in EVENTS:
        others = [e for e in EVENTS if e != ev]
        score = [np.mean([pooled(gated(e, tau)) for e in others]) for tau in taus]
        tau = taus[int(np.argmax(score))]
        rows.append({"Event": ev, "Learned tau (m)": tau, "M2": ev_iou["M2", "AW"][EVENTS.index(ev)],
                     "M5": ev_iou["M5", "AW"][EVENTS.index(ev)], "Gate, learned tau": pooled(gated(ev, tau)),
                     f"Gate, tau = {SPEC_TAU:g} m": pooled(gated(ev, SPEC_TAU))})
    gate = pd.DataFrame(rows)
    gate.loc[len(gate)] = ["Mean of 11", gate["Learned tau (m)"].mean(), *gate.iloc[:, 2:].mean()]
    show("T9 relief gate", gate)
    sens = pd.DataFrame({"tau (m)": taus, "Mean IoU": [np.mean([pooled(gated(e, t)) for e in EVENTS]) for t in taus]})
    sens.to_csv(os.path.join(out, "gate_sensitivity.csv"), index=False)

    # Figures ---------------------------------------------------------------------
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = np.arange(len(bins))
    for k, (m, name, col) in enumerate((("M2", "M2: radar + MRF smoothing", BLUE),
                                        ("M5", "M5: radar + contour tree on DEM", ORANGE))):
        ax.bar(x + (k - 0.5) * 0.4, bins[m], 0.38, color=col, label=name, zorder=2)
    ax.axvline(3.5, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.text(3.45, max(bins.M2.max(), bins.M5.max()) * 1.12, "5 m",
            color=MUTED, fontsize=8, ha="right", va="top")
    ax.set_xticks(x, [f"{b}\nn={n}" for b, n in zip(bins["Relief bin (m)"], bins["Chips"])], fontsize=7.5)
    ax.set_xlabel("Chip relief, P95 - P5 of GLO-30 elevation (m)")
    ax.set_ylabel("Water IoU (pooled)")
    ax.set_ylim(0, max(bins.M2.max(), bins.M5.max()) * 1.18)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_relief_bins.png"), dpi=250)

    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    y, lo_, hi_ = bins["M5-M2"], bins["CI low"], bins["CI high"]
    ax.axhline(0, color=INK, lw=0.8)
    ax.errorbar(x, y, yerr=[y - lo_, hi_ - y], fmt="o", color=ORANGE, ms=5, capsize=3, lw=1.2)
    ax.axvline(3.5, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(x, [f"{b}\nn={n}" for b, n in zip(bins["Relief bin (m)"], bins["Chips"])], fontsize=7.5)
    ax.set_xlabel("Chip relief, P95 - P5 of GLO-30 elevation (m)")
    ax.set_ylabel("IoU gain, M5 - M2\n(95% bootstrap CI)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_relief_gain_ci.png"), dpi=250)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    gain = ev_iou["M5", "AW"] - ev_iou["M2", "AW"]
    ax.axhline(0, color=INK, lw=0.8)
    ax.scatter(relief_med, gain, s=36, color=ORANGE, edgecolor="white", lw=1.5, zorder=3)
    for ev, rx, gy in zip(EVENTS, relief_med, gain):
        ax.annotate(ev, (rx, gy), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xscale("log")
    ax.set_xticks([4, 6, 10, 20, 40, 60], ["4", "6", "10", "20", "40", "60"])
    ax.minorticks_off()
    ax.set_xlabel("Median chip relief of the event (m, log scale)")
    ax.set_ylabel("IoU gain, M5 - M2")
    rho = spearmanr(relief_med, gain)
    ax.set_title(f"Held-out events (Spearman rho = {rho[0]:.2f}, p = {rho[1]:.3f})", fontsize=8.5, color=MUTED)
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_event_gain_vs_relief.png"), dpi=250)
    print(f"\nTables and figures written to {out}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
