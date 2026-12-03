-- The study group: young or new Rockies-org hitters in 2026.
-- Run after build_player_seasons.sql:
--   python run_sql.py rockies_young_hitters.sql
--
-- Rule: age 26 or under (as of June 30, 2026), with at least 50 PA for the
--       Rockies org in 2026. (An "or debuted in 2025-26" rule was tried first, but it
--       pulled in 27-30 year-old depth players, which isn't the question here.)
--
-- Team codes depend on level: in Triple-A data 'COL' is Columbus (Guardians),
-- so the Rockies are 'COL' in MLB and 'ABQ' (Albuquerque) in Triple-A.

copy (
    with rockies_2026 as (
        select *
        from 'data/player_seasons.parquet'
        where season = 2026
          and ((level = 'MLB' and main_team = 'COL') or (level = 'AAA' and main_team = 'ABQ'))
    ),
    by_player as (
        select batter,
               sum(pa) filter (where level = 'MLB') as mlb_pa,
               sum(pa) filter (where level = 'AAA') as aaa_pa
        from rockies_2026
        group by batter
    )
    select p.name,
           b.batter,
           date_part('year', age(date '2026-06-30', cast(p.birth_date as date))) as age_2026,
           p.mlb_debut_date,
           p.primary_position as pos,
           coalesce(b.mlb_pa, 0) as mlb_pa_2026,
           coalesce(b.aaa_pa, 0) as aaa_pa_2026
    from by_player b
    join 'data/players.parquet' p on p.player_id = b.batter
    where date_part('year', age(date '2026-06-30', cast(p.birth_date as date))) <= 26
      and coalesce(b.mlb_pa, 0) + coalesce(b.aaa_pa, 0) >= 50
) to 'data/study_group.parquet' (format parquet);

-- Their raw 2026 numbers by level: the "before" picture the model will shrink.
select g.name, g.age_2026, s.level, s.pa,
       s.k_rate, s.bb_rate, s.chase_rate, s.whiff_rate, round(s.ev90, 1) as ev90
from 'data/study_group.parquet' g
join 'data/player_seasons.parquet' s
  on s.batter = g.batter and s.season = 2026
 and ((s.level = 'MLB' and s.main_team = 'COL') or (s.level = 'AAA' and s.main_team = 'ABQ'))
order by g.mlb_pa_2026 + g.aaa_pa_2026 desc, s.level desc;
