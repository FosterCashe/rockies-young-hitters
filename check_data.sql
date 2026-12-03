-- Sanity checks after the pull. Run from the folder that contains /data:
--   python run_sql.py check_data.sql        (all queries)
--   python run_sql.py check_data.sql 1      (just query 1)

-- 1. Triple-A: did every season come through?
--    Expect a few hundred thousand pitches and ~2,000+ games per season.
select game_year, count(*) as pitches,
       count(distinct game_pk) as games, count(distinct batter) as batters
from 'data/aaa_*.parquet'
group by all order by game_year;

-- 2. MLB: same check (run after the MLB pull finishes).
--    Expect ~700k pitches and ~2,430 games a season (~900 games in 2020).
select game_year, count(*) as pitches,
       count(distinct game_pk) as games, count(distinct batter) as batters
from 'data/mlb_*.parquet'
group by all order by game_year;

-- 3. Find Albuquerque's team code in the Triple-A data (needed for query 4).
select home_team, count(distinct game_pk) as home_games
from 'data/aaa_2026.parquet'
group by 1 order by 1;

-- 4. The selection rule: Rockies hitters age 25 or under (baseball age,
--    as of June 30, 2026) with 2026 plate appearances in MLB or Triple-A.
--    Replace 'ABQ' with whatever query 3 shows for Albuquerque.
with pa as (
    select 'MLB' as level, batter,
           case when inning_topbot = 'Top' then away_team else home_team end as bat_team
    from 'data/mlb_2026.parquet' where events is not null
    union all
    select 'AAA', batter,
           case when inning_topbot = 'Top' then away_team else home_team end
    from 'data/aaa_2026.parquet' where events is not null
)
select p.name,
       date_part('year', age(date '2026-06-30', cast(p.birth_date as date))) as age_2026,
       p.mlb_debut_date,
       count(*) filter (where level = 'MLB') as mlb_pa_2026,
       count(*) filter (where level = 'AAA') as aaa_pa_2026
from pa
join 'data/players.parquet' p on p.player_id = pa.batter
where (level = 'MLB' and bat_team = 'COL')
   or (level = 'AAA' and bat_team = 'ABQ')
group by all
having age_2026 <= 25
order by mlb_pa_2026 + aaa_pa_2026 desc;
