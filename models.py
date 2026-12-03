"""
All four skill models + the backtest, for the Rockies young-hitter study.

Run from the project folder (after build_player_seasons.sql and
rockies_young_hitters.sql):
    python models.py

Setup (once):
    python -m pip install pymc nutpie arviz

Writes everything to data/results/ (small CSVs, upload these):
    summary.csv           one row per study-group player, all four skills
    <kpi>_players.csv     detail per skill: raw numbers, estimate, 80% interval
    model_facts.csv       level gap, spread of talent, stabilization, sampler checks
    backtest_summary.csv  does the model beat simple alternatives, and are
                          its 80% intervals right about 80% of the time?
    backtest_rows.csv     every prediction behind the backtest

THE MODEL (same shape for every skill)
--------------------------------------
For rate skills (K%, chase, whiff), on the log-odds scale:

    log-odds(rate) = alpha[level, season]   league baseline at that level and year
                   + theta[player]          the player's true skill, same at every level
                   + eps[player-season]     this season's wobble around his true skill
    count ~ Binomial(opportunities, rate)

    theta ~ Normal(0, sigma)   sigma = spread of true skill across hitters
    eps   ~ Normal(0, tau)     tau   = how much a hitter's skill moves season to season

eps is what keeps the intervals honest: a prospect's skill isn't fixed, so
"what will he do next year" has to include that movement, not just sample luck.

Players who batted at both levels are what let the model learn the gap between
Triple-A and MLB. Nobody tells it the gap.

Top-end exit velo (90th percentile EV) is a measured number, not a count, so
it uses a normal model with the same structure:

    ev90 ~ Normal(alpha[level, season] + theta[player], sqrt(se^2 + tau^2))

where se is the sampling error of a 90th percentile given his batted-ball count.
"""

from pathlib import Path

import arviz as az
import duckdb
import numpy as np
import pandas as pd
import pymc as pm

OUT = Path("data/results")
OUT.mkdir(parents=True, exist_ok=True)

FIT_SEASONS = [2025, 2026]
TARGET_SEASON = 2026
DRAWS, TUNE, CHAINS = 1500, 1500, 4
SEED = 42
rng = np.random.default_rng(SEED)

# name: (kind, numerator, denominator, lower_is_better, min opportunities in backtest)
KPIS = {
    "k_rate":     ("binom", "k",      "pa",                  True,  100),
    "chase_rate": ("binom", "chases", "pitches_out_of_zone", True,  150),
    "whiff_rate": ("binom", "whiffs", "swings",              True,  150),
    "ev90":       ("normal", "ev90",  "bbe",                 False, 50),
}
LABELS = {"k_rate": "K%", "chase_rate": "Chase rate", "whiff_rate": "Whiff rate",
          "ev90": "Top-end exit velo (90th pct, mph)"}


def invlogit(x):
    return 1 / (1 + np.exp(-x))


def logit(p):
    return np.log(p / (1 - p))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load(seasons):
    s = ", ".join(str(x) for x in seasons)
    df = duckdb.execute(f"""
        select s.*
        from 'data/player_seasons.parquet' s
        left join 'data/players.parquet' p on p.player_id = s.batter
        where s.season in ({s})
          and coalesce(p.primary_position, '') <> 'P'   -- pitchers batting
    """).df()
    df["group"] = df["level"] + "_" + df["season"].astype(str)
    return df


def kpi_rows(df, kpi):
    kind, num, den, _, _ = KPIS[kpi]
    if kind == "binom":
        d = df[df[den] > 0].copy()
    else:
        d = df[(df["bbe"] >= 10) & df["ev90"].notna()].copy()
        # Sampling error of a 90th percentile, using each level's typical EV spread:
        # se ~= sqrt(.9*.1) / density at the 90th pct / sqrt(n) ~= 1.71 * sd / sqrt(n)
        pooled_sd = d.groupby("level").apply(
            lambda g: np.average(g["ev_sd"].fillna(g["ev_sd"].median()), weights=g["bbe"]),
            include_groups=False)
        d["se"] = 1.71 * d["level"].map(pooled_sd) / np.sqrt(d["bbe"])
    return d.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def fit(d, kpi):
    kind, num, den, _, _ = KPIS[kpi]
    p_idx, players = pd.factorize(d["batter"])
    g_idx, groups = pd.factorize(d["group"])

    with pm.Model(coords={"player": players, "group": groups}):
        if kind == "binom":
            center = logit(d[num].sum() / d[den].sum())
            alpha = pm.Normal("alpha", center, 0.5, dims="group")
            sigma = pm.HalfNormal("sigma", 0.5)
            tau = pm.HalfNormal("tau", 0.3)
            theta = pm.Deterministic("theta", sigma * pm.Normal("z", 0, 1, dims="player"),
                                     dims="player")
            eps = tau * pm.Normal("e", 0, 1, shape=len(d))
            p = pm.math.invlogit(alpha[g_idx] + theta[p_idx] + eps)
            pm.Binomial("obs", n=d[den].values, p=p, observed=d[num].values)
        else:
            alpha = pm.Normal("alpha", d["ev90"].mean(), 5, dims="group")
            sigma = pm.HalfNormal("sigma", 3)
            tau = pm.HalfNormal("tau", 2)
            theta = pm.Deterministic("theta", sigma * pm.Normal("z", 0, 1, dims="player"),
                                     dims="player")
            pm.Normal("obs", alpha[g_idx] + theta[p_idx],
                      pm.math.sqrt(d["se"].values ** 2 + tau ** 2),
                      observed=d["ev90"].values)

        try:
            idata = pm.sample(DRAWS, tune=TUNE, chains=CHAINS, nuts_sampler="nutpie",
                              random_seed=SEED, progressbar=False)
        except Exception:
            idata = pm.sample(DRAWS, tune=TUNE, chains=CHAINS, random_seed=SEED,
                              progressbar=False)
    return idata


def draws(idata, name, **sel):
    x = idata.posterior[name]
    if sel:
        x = x.sel(**sel)
    return x.values.ravel()


def season_draws(idata, kpi, group, batter):
    """Expected rate (or ev90) for this player in a NEW season at this level:
    baseline + true skill + a fresh season wobble. No sample-size luck."""
    kind = KPIS[kpi][0]
    a = draws(idata, "alpha", group=group)
    th = draws(idata, "theta", player=batter)
    eps = draws(idata, "tau") * rng.standard_normal(len(a))
    return invlogit(a + th + eps) if kind == "binom" else a + th + eps


def observed_draws(idata, kpi, group, batter, n):
    """Predicted OBSERVED value given n opportunities: adds sample-size luck.
    This is what the backtest compares against reality."""
    kind = KPIS[kpi][0]
    mu = season_draws(idata, kpi, group, batter)
    if kind == "binom":
        return rng.binomial(int(n), mu) / n
    return mu  # sample noise for ev90 is added by the caller (needs se)


# ---------------------------------------------------------------------------
# Facts about each model (for the methods slide)
# ---------------------------------------------------------------------------
def model_facts(idata, d, kpi):
    kind, num, den, _, _ = KPIS[kpi]
    summ = az.summary(idata, var_names=["alpha", "sigma", "tau"])
    theta_rhat = az.summary(idata, var_names=["theta"])["r_hat"].max()
    sigma, tau = np.median(draws(idata, "sigma")), np.median(draws(idata, "tau"))

    mlb, aaa = f"MLB_{TARGET_SEASON}", f"AAA_{TARGET_SEASON}"
    gap = draws(idata, "alpha", group=mlb) - draws(idata, "alpha", group=aaa)
    base = d[d["group"] == aaa]
    mlb_rows = d[d["group"] == mlb]
    facts = {"kpi": kpi, "label": LABELS[kpi],
             "n_rows": len(d), "n_hitters": d["batter"].nunique(),
             "sigma": sigma, "tau": tau,
             "max_rhat": float(max(summ["r_hat"].max(), theta_rhat)),
             "min_ess_bulk": float(summ["ess_bulk"].min())}
    if kind == "binom":
        p_aaa = base[num].sum() / base[den].sum()
        p_mlb = mlb_rows[num].sum() / mlb_rows[den].sum()
        trans = invlogit(logit(p_aaa) + gap)
        facts.update({
            "aaa_league_avg": p_aaa, "mlb_league_avg": p_mlb,
            "aaa_avg_hitter_in_mlb": np.mean(trans),
            "aaa_avg_hitter_in_mlb_low80": np.percentile(trans, 10),
            "aaa_avg_hitter_in_mlb_high80": np.percentile(trans, 90),
            # opportunities at which own data and league prior get equal weight
            "half_weight_point": 1 / ((sigma ** 2 + tau ** 2) * p_mlb * (1 - p_mlb)),
            "opportunity": den,
        })
    else:
        ev_aaa = np.average(base["ev90"], weights=base["bbe"])
        ev_mlb = np.average(mlb_rows["ev90"], weights=mlb_rows["bbe"])
        facts.update({
            "aaa_league_avg": ev_aaa, "mlb_league_avg": ev_mlb,
            "aaa_avg_hitter_in_mlb": ev_aaa + np.mean(gap),
            "aaa_avg_hitter_in_mlb_low80": ev_aaa + np.percentile(gap, 10),
            "aaa_avg_hitter_in_mlb_high80": ev_aaa + np.percentile(gap, 90),
            "half_weight_point": None, "opportunity": "bbe",
        })
    return facts


# ---------------------------------------------------------------------------
# Study-group results
# ---------------------------------------------------------------------------
def player_results(idata, d, kpi, league_avg):
    kind, num, den, lower_better, _ = KPIS[kpi]
    study = duckdb.execute("select * from 'data/study_group.parquet'").df()
    known = set(idata.posterior["theta"].coords["player"].values)
    rows = []
    for _, g in study.iterrows():
        if g["batter"] not in known:
            continue
        est = season_draws(idata, kpi, f"MLB_{TARGET_SEASON}", g["batter"])
        row = {"name": g["name"], "batter": g["batter"], "age": g["age_2026"]}
        for lvl in ["AAA", "MLB"]:
            r = d[(d["batter"] == g["batter"]) & (d["group"] == f"{lvl}_{TARGET_SEASON}")]
            row[f"{lvl.lower()}_n_2026"] = int(r[den].sum()) if len(r) else 0
            if len(r) == 0:
                row[f"{lvl.lower()}_raw_2026"] = np.nan
            elif kind == "binom":
                row[f"{lvl.lower()}_raw_2026"] = r[num].sum() / r[den].sum()
            else:
                row[f"{lvl.lower()}_raw_2026"] = r["ev90"].iloc[0]
        better = est < league_avg if lower_better else est > league_avg
        row.update({"mlb_equiv_est": est.mean(),
                    "low80": np.percentile(est, 10), "high80": np.percentile(est, 90),
                    "p_better_than_mlb_avg": better.mean(),
                    "mlb_league_avg": league_avg})
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("mlb_equiv_est", ascending=lower_better)
    out.to_csv(OUT / f"{kpi}_players.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# Backtest: fit on 2025 only, predict 2026
# ---------------------------------------------------------------------------
def backtest(kpi):
    kind, num, den, lower_better, min_n = KPIS[kpi]
    train = kpi_rows(load([2025]), kpi)
    test = kpi_rows(load([2026]), kpi)
    idata = fit(train, kpi)

    known = set(idata.posterior["theta"].coords["player"].values)
    test = test[test["batter"].isin(known) & (test[den] >= min_n)]

    # Simple alternatives a person might use instead of a model
    if kind == "binom":
        lg = train.groupby("level").apply(lambda g: g[num].sum() / g[den].sum(),
                                          include_groups=False)
        raw_all = train.groupby("batter").apply(lambda g: g[num].sum() / g[den].sum(),
                                                include_groups=False)
    else:
        lg = train.groupby("level").apply(lambda g: np.average(g["ev90"], weights=g["bbe"]),
                                          include_groups=False)
        raw_all = train.groupby("batter").apply(lambda g: np.average(g["ev90"], weights=g["bbe"]),
                                                include_groups=False)
    raw_same = train.set_index(["batter", "level"])
    raw_same = (raw_same[num] / raw_same[den]) if kind == "binom" else raw_same["ev90"]

    rows = []
    for _, r in test.iterrows():
        group = f"{r['level']}_2025"   # league environment held at 2025 levels
        if kind == "binom":
            actual = r[num] / r[den]
            pred = observed_draws(idata, kpi, group, r["batter"], r[den])
        else:
            actual = r["ev90"]
            pred = season_draws(idata, kpi, group, r["batter"]) + r["se"] * rng.standard_normal(DRAWS * CHAINS)
        naive = raw_same.get((r["batter"], r["level"]), raw_all[r["batter"]])
        lo, hi = np.percentile(pred, [10, 90])
        rows.append({"kpi": kpi, "batter": r["batter"], "level": r["level"], "n_2026": r[den],
                     "actual_2026": actual, "model_pred": pred.mean(), "low80": lo, "high80": hi,
                     "in_80_interval": lo <= actual <= hi,
                     "naive_last_year": naive, "league_avg": lg[r["level"]]})
    return pd.DataFrame(rows)


def summarize_backtest(bt):
    out = []
    for kpi, g in bt.groupby("kpi"):
        for level, h in list(g.groupby("level")) + [("ALL", g)]:
            err = lambda c: np.mean(np.abs(h[c] - h["actual_2026"]))
            out.append({"kpi": kpi, "level": level, "n_players": len(h),
                        "mae_model": err("model_pred"),
                        "mae_last_year_raw": err("naive_last_year"),
                        "mae_league_avg": err("league_avg"),
                        "coverage_80": h["in_80_interval"].mean()})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
if __name__ == "__main__":   # required on Windows for multi-chain sampling
    all_df = load(FIT_SEASONS)
    facts, summaries, bts = [], [], []

    for kpi in KPIS:
        print(f"\n===== {LABELS[kpi]}: full fit (2025-2026) =====")
        d = kpi_rows(all_df, kpi)
        idata = fit(d, kpi)
        f = model_facts(idata, d, kpi)
        facts.append(f)
        print(f"sampler: max r_hat {f['max_rhat']:.3f}, min ESS {f['min_ess_bulk']:.0f}")
        res = player_results(idata, d, kpi, f["mlb_league_avg"])
        summaries.append(res.set_index("name")[["mlb_equiv_est", "low80", "high80",
                                                "p_better_than_mlb_avg"]]
                         .add_prefix(f"{kpi}__"))
        print(res[["name", "mlb_equiv_est", "low80", "high80", "p_better_than_mlb_avg"]]
              .round(3).to_string(index=False))

        print(f"\n===== {LABELS[kpi]}: backtest (fit 2025, predict 2026) =====")
        bts.append(backtest(kpi))

    pd.DataFrame(facts).to_csv(OUT / "model_facts.csv", index=False)
    study = duckdb.execute("select name, age_2026, pos, mlb_pa_2026, aaa_pa_2026 "
                           "from 'data/study_group.parquet'").df().set_index("name")
    study.join(pd.concat(summaries, axis=1)).to_csv(OUT / "summary.csv")
    bt = pd.concat(bts, ignore_index=True)
    bt.to_csv(OUT / "backtest_rows.csv", index=False)
    bsum = summarize_backtest(bt)
    bsum.to_csv(OUT / "backtest_summary.csv", index=False)

    print("\n===== Backtest summary (want coverage_80 near 0.80, mae_model lowest) =====")
    print(bsum.round(4).to_string(index=False))
    print(f"\nAll results saved to {OUT.resolve()}")
