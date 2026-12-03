-- Roll pitch-level Statcast data up to one row per batter, season, and level.
-- Run from the project folder (the one that contains /data):
--   python run_sql.py build_player_seasons.sql
-- Output: data/player_seasons.parquet
--
-- Counts are kept alongside rates on purpose: the Bayesian model needs the
-- numerator AND the denominator, because 8 K in 20 PA is much weaker evidence
-- than 40 K in 100 PA even though the rate is the same.

create or replace temp view pitches as
select 'MLB' as level, game_year, game_pk, batter, events, description, zone,
       type, bb_type, launch_speed,
       case when inning_topbot = 'Top' then away_team else home_team end as bat_team
from 'data/mlb_*.parquet'
union all
select 'AAA', game_year, game_pk, batter, events, description, zone,
       type, bb_type, launch_speed,
       case when inning_topbot = 'Top' then away_team else home_team end
from 'data/aaa_*.parquet';

create or replace temp view flagged as
select *,
    -- A plate appearance ended on this pitch. Baserunning-only events
    -- (steals, pickoffs, wild pitches) also fill `events` but are not PAs.
    events is not null and events not in (
        'caught_stealing_2b','caught_stealing_3b','caught_stealing_home',
        'pickoff_1b','pickoff_2b','pickoff_3b',
        'pickoff_caught_stealing_2b','pickoff_caught_stealing_3b','pickoff_caught_stealing_home',
        'stolen_base_2b','stolen_base_3b','stolen_base_home',
        'wild_pitch','passed_ball','truncated_pa','game_advisory'
    ) as is_pa,
    -- Full swings only. Bunts are a different act and would muddy whiff and chase.
    description in ('swinging_strike','swinging_strike_blocked','foul','foul_tip','hit_into_play') as is_swing,
    -- Foul tips count as contact here (the ball touched the bat), not as whiffs.
    description in ('swinging_strike','swinging_strike_blocked') as is_whiff,
    -- Statcast zones 1-9 are in the strike zone, 11-14 are outside it.
    zone between 11 and 14 as is_out_of_zone,
    type = 'X' and launch_speed is not null as is_bbe
from pitches;

copy (
    select
        batter,
        game_year as season,
        level,
        count(*)                                        as pitches_seen,

        -- K% and BB%
        count(*) filter (is_pa)                         as pa,
        count(*) filter (is_pa and events in ('strikeout','strikeout_double_play')) as k,
        count(*) filter (is_pa and events in ('walk','intent_walk'))               as bb,

        -- Chase rate: swings at pitches outside the zone / pitches outside the zone
        count(*) filter (is_out_of_zone)                as pitches_out_of_zone,
        count(*) filter (is_out_of_zone and is_swing)   as chases,

        -- Whiff rate: misses / swings
        count(*) filter (is_swing)                      as swings,
        count(*) filter (is_whiff)                      as whiffs,

        -- Power and batted-ball profile
        count(*) filter (is_bbe)                        as bbe,
        quantile_cont(launch_speed, 0.9) filter (is_bbe) as ev90,
        avg(launch_speed)    filter (is_bbe)            as ev_mean,
        stddev_samp(launch_speed) filter (is_bbe)       as ev_sd,
        count(*) filter (is_bbe and launch_speed >= 95) as hard_hit,
        count(*) filter (is_bbe and bb_type = 'ground_ball') as ground_balls
    from flagged
    group by batter, game_year, level
) to 'data/player_seasons_raw.parquet' (format parquet);

-- Team a player batted for most often that season (handles mid-season moves),
-- plus rates for eyeballing. The model uses the counts, not these rates.
copy (
    with team_pa as (
        select batter, game_year as season, level, bat_team, count(*) filter (is_pa) as n
        from flagged group by all
    ),
    main_team as (
        select batter, season, level, arg_max(bat_team, n) as main_team
        from team_pa group by all
    )
    select r.*,
           m.main_team,
           round(k::double      / nullif(pa, 0), 3)                  as k_rate,
           round(bb::double     / nullif(pa, 0), 3)                  as bb_rate,
           round(chases::double / nullif(pitches_out_of_zone, 0), 3) as chase_rate,
           round(whiffs::double / nullif(swings, 0), 3)              as whiff_rate,
           round(hard_hit::double / nullif(bbe, 0), 3)               as hard_hit_rate,
           round(ground_balls::double / nullif(bbe, 0), 3)           as gb_rate
    from 'data/player_seasons_raw.parquet' r
    join main_team m using (batter, season, level)
) to 'data/player_seasons.parquet' (format parquet);

-- Quick look: the 20 heaviest-used 2026 Rockies-org hitters.
-- Replace 'ABQ' with Albuquerque's real code from check_data.sql query 3.
select batter, level, main_team, pa, k_rate, bb_rate, chase_rate, whiff_rate,
       round(ev90, 1) as ev90
from 'data/player_seasons.parquet'
where season = 2026 and main_team in ('COL', 'ABQ')
order by pa desc
limit 20;
