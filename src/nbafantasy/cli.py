"""`nbafantasy` command line entry point.

Replaces the 0-byte run_pipeline.py. The pipeline order used to exist only as a
sentence in a docstring — "injury FOPC -> age FOPC -> role FOPC -> build
dataset" — which meant reproducing the paper required knowing which module to
run from which directory in which order. `nbafantasy features` now enforces
that order in code.

Quickstart (README):

    nbafantasy features
    nbafantasy build-dataset
    nbafantasy train rf
    nbafantasy predict --posthoc-injury
    nbafantasy evaluate

Every subcommand delegates to the module that already did the work; this file
holds no modeling logic.
"""

from __future__ import annotations

import argparse
import sys

from nbafantasy import __version__
from nbafantasy.paths import DATA_EXTERNAL, DATA_PROCESSED, DATA_RAW, ensure_dirs

# Seasons the modeling dataset reads. Training targets 2020-2023 use injury FOPC
# from the prior season; the 2024 predict slice uses 2023. See build_dataset.
INJURY_YEARS = [2019, 2020, 2021, 2022, 2023]
TARGET_YEARS = [2020, 2021, 2022, 2023, 2024]

DEFAULT_INJURY_CSV = DATA_EXTERNAL / "nba_injuries_2018_2023.csv"


def _banner(text: str) -> None:
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------
def cmd_collect(args: argparse.Namespace) -> int:
    ensure_dirs()
    what = args.what

    if what == "game-logs":
        from nbafantasy.collect.get_game_logs import ensure_stats_nba_tls, main as run
        ensure_stats_nba_tls(insecure_requested=args.ssl_insecure)
        run()
    elif what == "rosters":
        from nbafantasy.collect.nba_roster_source import get_opening_day_roster
        for year in args.seasons or [2024]:
            df = get_opening_day_roster(str(year))
            out = DATA_RAW / f"opening_day_rosters_{year}.csv"
            df.to_csv(out, index=False)
            print(f"Wrote {out} ({len(df)} rows)")
    elif what == "news":
        from nbafantasy.collect.scrape_nba_news import scrape
        scrape()
    elif what == "beat-writers":
        # descoped by PRD-5; needs the `scraping` extra
        from nbafantasy.collect.beat_writer.scraper import main as run
        run()
    else:  # pragma: no cover - argparse restricts choices
        raise ValueError(what)
    return 0


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------
def cmd_features(args: argparse.Namespace) -> int:
    """Season aggregation, then the FOPC modules in their required order.

    Order matters: role FOPC reads the roster-role exports, and build-dataset
    joins all three FOPC blocks per season. Running them out of order silently
    produces zero-filled FOPC columns rather than an error.
    """
    ensure_dirs()
    processed = DATA_PROCESSED

    if not args.skip_aggregate:
        _banner("Season aggregation (game-level -> season-level)")
        from nbafantasy.features.aggregate_season_level import run_aggregation
        paths = run_aggregation(processed)
        print(f"Wrote {len(paths)} season-level file(s)")

    _banner("Roster roles (input to role FOPC)")
    from nbafantasy.features.roster_roles import PROCESSED as ROLE_OUT, run as run_roster_roles
    for year in args.target_years:
        try:
            player_df, team_df, season_df = run_roster_roles(str(year))
        except FileNotFoundError as exc:
            print(f"  {year}: skipped ({exc})")
            continue
        ROLE_OUT.mkdir(parents=True, exist_ok=True)
        player_df.to_csv(ROLE_OUT / f"roster_roles_players_{year}.csv", index=False)
        team_df.to_csv(ROLE_OUT / f"roster_roles_teams_{year}.csv", index=False)
        season_df.to_csv(ROLE_OUT / f"roster_roles_player_season_{year}.csv", index=False)
        print(f"  {year}: {len(season_df)} player-season rows")

    _banner("1/3 Injury FOPC")
    from nbafantasy.features.injury_fopc_rules import (
        build_injury_events_detail,
        build_injury_rule_features,
    )
    injury_csv = args.injury_csv or DEFAULT_INJURY_CSV
    if not injury_csv.exists():
        print(f"Injury source CSV not found: {injury_csv}", file=sys.stderr)
        return 1
    for year in args.injury_years:
        events = build_injury_events_detail(injury_csv, target_season_end_year=year, processed_dir=processed)
        events.to_csv(processed / f"injury_fopc_events_{year}.csv", index=False)
        features = build_injury_rule_features(injury_csv, target_season_end_year=year, processed_dir=processed)
        features.to_csv(processed / f"injury_fopc_features_{year}.csv", index=False)
        print(f"  {year}: {len(events)} IL stints -> {len(features)} players")

    _banner("2/3 Age FOPC")
    from nbafantasy.features.age_fopc_rules import write_age_fopc_features_csv
    for year in args.target_years:
        out = write_age_fopc_features_csv(year, processed)
        print(f"  {year}: {out.name}")

    _banner("3/3 Role FOPC")
    from nbafantasy.features.player_role_fopc import save_player_role_fopc_features
    for year in args.target_years:
        out = save_player_role_fopc_features(year, processed_dir=processed, raw_dir=DATA_RAW)
        print(f"  {year}: {out.name}")

    print("\nFeature pipeline complete. Next: nbafantasy build-dataset")
    return 0


# ---------------------------------------------------------------------------
# build-dataset / train / predict / evaluate
# ---------------------------------------------------------------------------
def cmd_build_dataset(args: argparse.Namespace) -> int:
    ensure_dirs()
    from nbafantasy.modeling.build_dataset import main as run
    run()
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    ensure_dirs()
    if args.model == "rf":
        from nbafantasy.modeling.train_rf import main as run
        run()
    else:
        from nbafantasy.modeling.train_xgb import main as run
        run()
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """The paper's best model. Post-hoc injury injection is the default."""
    ensure_dirs()
    from nbafantasy.modeling.predict_posthoc import main as run
    forwarded = [] if args.posthoc_injury else ["--no-posthoc-injury"]
    if args.output is not None:
        forwarded += ["--output", str(args.output)]
    run(forwarded)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from nbafantasy.evaluation.compare_models import main as run
    run([])
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    from pathlib import Path

    p = argparse.ArgumentParser(prog="nbafantasy", description=__doc__.split("\n\n")[0])
    p.add_argument("--version", action="version", version=f"nbafantasy {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("collect", help="fetch raw inputs into data/raw/")
    c.add_argument(
        "what",
        nargs="?",
        default="game-logs",
        choices=["game-logs", "rosters", "news", "beat-writers"],
    )
    c.add_argument("--seasons", type=int, nargs="*", help="season end years (rosters only)")
    c.add_argument("--ssl-insecure", action="store_true", help="skip TLS verification (game-logs only)")
    c.set_defaults(func=cmd_collect)

    f = sub.add_parser(
        "features",
        help="season aggregation + FOPC modules in the required order",
        description=cmd_features.__doc__,
    )
    f.add_argument("--injury-csv", type=Path, default=None, help=f"default: {DEFAULT_INJURY_CSV}")
    f.add_argument("--injury-years", type=int, nargs="*", default=INJURY_YEARS)
    f.add_argument("--target-years", type=int, nargs="*", default=TARGET_YEARS)
    f.add_argument("--skip-aggregate", action="store_true", help="reuse existing season_level_dataset_*.csv")
    f.set_defaults(func=cmd_features)

    b = sub.add_parser("build-dataset", help="assemble modeling training/predict CSVs")
    b.set_defaults(func=cmd_build_dataset)

    t = sub.add_parser("train", help="fit models and write predictions")
    t.add_argument("model", choices=["rf", "xgb"])
    t.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict", help="RF predictions with post-hoc injury FOPC (paper best)")
    group = pr.add_mutually_exclusive_group()
    group.add_argument("--posthoc-injury", dest="posthoc_injury", action="store_true", default=True)
    group.add_argument("--no-posthoc-injury", dest="posthoc_injury", action="store_false")
    pr.add_argument("--output", type=Path, default=None)
    pr.set_defaults(func=cmd_predict)

    e = sub.add_parser("evaluate", help="rank MAE for every model generation on the common set")
    e.set_defaults(func=cmd_evaluate)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
