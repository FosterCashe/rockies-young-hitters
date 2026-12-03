"""
Run a .sql file with DuckDB and print every query's results.

    python run_sql.py check_data.sql
    python run_sql.py check_data.sql 1      # only the 1st query
    python run_sql.py build_player_seasons.sql

Run it from the project folder (the one that contains /data).
"""
import sys

import duckdb


def split_statements(sql: str):
    """Split on semicolons, dropping blocks that are only comments."""
    out = []
    for stmt in sql.split(";"):
        code = [l for l in stmt.splitlines() if l.strip() and not l.strip().startswith("--")]
        if code:
            out.append(stmt.strip())
    return out


path = sys.argv[1]
only = int(sys.argv[2]) if len(sys.argv) > 2 else None
stmts = split_statements(open(path, encoding="utf-8").read())

con = duckdb.connect()
for i, stmt in enumerate(stmts, start=1):
    if only is not None and i != only:
        continue
    first_comment = next((l.strip() for l in stmt.splitlines() if l.strip().startswith("--")), "")
    print(f"\n=== Query {i} {first_comment}")
    try:
        result = con.sql(stmt)
        if result is not None:
            result.show(max_rows=60, max_width=250)
        else:
            print("done")
    except Exception as e:
        print(f"ERROR: {e}")
