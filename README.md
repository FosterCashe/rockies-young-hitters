# A Bayesian look at young Rockies hitters

A hierarchical Bayesian model that estimates true skill for young Colorado Rockies hitters from small, mixed Triple-A and MLB samples, using public Statcast data from 2025 and 2026.

The question: when a hitter has 79 MLB plate appearances and 443 in Triple-A, and the two disagree, how much should each be believed?

This is a first pass built on public data. The limits are listed below.

## What it does

For four skills (strikeout rate, chase rate, whiff rate, and 90th-percentile exit velocity), the model:

- estimates one true skill per hitter, shared across levels
- learns the Triple-A-to-MLB gap from hitters who played at both levels
- pulls small samples toward the league average, by an amount learned from about 1,390 hitters
- reports an MLB-equivalent estimate with an 80% interval for each hitter

```
count ~ Binomial(opportunities, p)
logit(p) = alpha[level, season] + theta[player] + eps[player-season]
theta ~ Normal(0, sigma)      sigma ~ HalfNormal(0.5)
eps   ~ Normal(0, tau)        tau   ~ HalfNormal(0.3)
```

Exit velocity uses a normal likelihood with the same structure. Models are fit with PyMC (NUTS, 4 chains).

## Results

Backtest: fit on 2025 only, predict each hitter's 2026 value, and compare against reusing his raw 2025 number.

| Skill | Model error | Reusing 2025 | 80% intervals that held |
|---|---|---|---|
| K% | 3.4 pts | 4.2 pts | 89% |
| Whiff rate | 3.0 pts | 3.6 pts | 84% |
| Chase rate | 3.3 pts | 3.8 pts | 70% |
| 90th-pct exit velo | 1.41 mph | 1.39 mph | 91% |

Error is mean absolute error across roughly 900 hitter samples per skill. The model helps most on small samples: K% error drops 22 to 23% for hitters under 400 PA and 8% above that. It adds nothing for exit velocity, which stabilizes quickly.

Per-hitter estimates are in `results/summary.csv`.

## Known limits

- **No park or elevation adjustment.** Rockies and Albuquerque hitters play half their games at altitude, where pitches break less, so their strikeout and whiff estimates are likely flattered. A park term is the first thing to add.
- Chase-rate intervals are too narrow (70% coverage against a nominal 80%). MLB chase rates ran about 2.4 points above prediction across the league in 2026.
- The Triple-A-to-MLB gap is the same for every hitter, and there is no aging trend.
- Only two seasons of data, and only Triple-A and MLB. Players in the lower minors are not covered.
- No scouting information, defense, or baserunning.

## How to run it

```
python -m pip install -r requirements.txt

python pull_statcast.py                       # downloads Statcast data (several hours, resumable)
python run_sql.py check_data.sql              # sanity checks on the download
python run_sql.py build_player_seasons.sql    # pitches -> one row per hitter, season, level
python run_sql.py rockies_young_hitters.sql   # selects the study group
python models.py                              # fits the models and runs the backtest
```

`models.py` writes its output to `data/results/`. The copies in `results/` here are from the run behind the numbers above.

## Files

| File | Purpose |
|---|---|
| `pull_statcast.py` | Downloads MLB (2015-2026) and Triple-A (2023-2026) pitch data and player info |
| `check_data.sql` | Row and game counts per season, team codes, study-group preview |
| `build_player_seasons.sql` | Defines plate appearances, swings, whiffs, chases, and batted balls, then aggregates |
| `rockies_young_hitters.sql` | Study group: age 26 or under, 50+ PA for Colorado or Albuquerque in 2026 |
| `run_sql.py` | Runs a `.sql` file with DuckDB |
| `models.py` | The four models, per-hitter results, and the backtest |

## Data

Pitch-level data comes from Baseball Savant (MLB Statcast) through `pybaseball` and `baseball-stats-python`. Player birth dates come from the MLB Stats API. The raw data is not included in this repository; `pull_statcast.py` downloads it.

One detail worth knowing: the team code `COL` means Colorado in MLB data and Columbus in Triple-A data, so every team filter here uses level and team together.

## How this was built

Built with Claude as a coding assistant, which wrote most of the Python and SQL. I chose the question, directed the analysis, ran the pipeline, and checked the results. I wanted this done quickly so Claude was a life-saver!
