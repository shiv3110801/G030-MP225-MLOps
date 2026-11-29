"""Inspect the original training data and reproduce the seven findings."""

import pandas as pd
import yaml

SENTINEL = 9999
LEAK = "billed_units_after_reading"
AC = "ac_hours_per_day"


def load_config():
    with open("params.yaml", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def find_unit_mixup(numeric, feeder):
    by_feeder = numeric.groupby(feeder).median()
    # Compare one feeder with the other two; look for a common exact unit ratio.
    for column in by_feeder:
        medians = by_feeder[column]
        for group, value in medians.items():
            peers = medians.drop(group)
            if peers.min() <= 0 or value <= 0 or peers.max() > 1.8 * peers.min():
                continue
            ratio = value / peers.median()
            scales = (10, 12, 60, 100, 1000)
            for scale in (*scales, *(1 / scale for scale in scales)):
                if abs(ratio / scale - 1) < 0.05:
                    return {"present": True, "column": column, "group_value": group, "factor": scale}
    return {"present": False, "column": None, "group_value": None, "factor": None}


def find_stuck_sensor(numeric, dates):
    days = pd.date_range(dates.min(), dates.max())
    longest = None
    for column in numeric:
        daily = numeric[column].groupby(dates).agg(["first", "nunique"])
        value = daily["first"].where(daily["nunique"].eq(1)).reindex(days)
        run_id = value.ne(value.shift()).cumsum()
        for _, run in value.dropna().groupby(run_id):
            if len(run) >= 7 and (longest is None or len(run) > longest[0]):
                longest = (len(run), column, run.index[0].date(), run.index[-1].date())
    if longest:
        _, column, start, end = longest
        return {"present": True, "column": column, "start_date": str(start), "end_date": str(end)}
    return {"present": False, "column": None, "start_date": None, "end_date": None}


def find_target_typos(target):
    ordered = target.sort_values(ignore_index=True)
    # A tenfold typo should leave a large gap and return to range after division.
    for split in ordered.diff().nlargest(5).index:
        ordinary, high = ordered.iloc[:split], ordered.iloc[split:]
        if (
            len(high) <= 0.05 * len(ordered)
            and high.min() > 3 * ordinary.max()
            and high.div(10).between(ordinary.min(), ordinary.max()).all()
        ):
            return {"present": True, "count": len(high)}
    return {"present": False, "count": None}


def inspect_data(train, later, holdout, config, *, show_evidence=False):
    target = config["target"]
    categories = config["categorical_features"]
    numeric = train[[column for column in config["features"] if column not in categories]].copy()
    sentinel_count = int(numeric[AC].eq(SENTINEL).sum())
    numeric[AC] = numeric[AC].mask(numeric[AC].eq(SENTINEL))
    duplicates = int(train.duplicated().sum())
    leaks = LEAK in train and LEAK not in holdout
    variants = next((column for column in categories if set(train[column]) - set(later[column])), None)

    if show_evidence:
        print("Columns found only in labeled training data:", sorted(set(train) - set(holdout)))
        if LEAK in train:
            print("Correlation of post-reading billing with target:", round(train[LEAK].corr(train[target]), 4))
        print("Numeric minima, means, medians and maxima by feeder:")
        print(numeric.groupby(train["feeder"]).agg(["min", "mean", "median", "max"]).T.to_string())
        print(f"AC readings marked {SENTINEL}: {sentinel_count}; duplicate rows: {duplicates}")
        print("Largest adjacent target gap:", int(train[target].sort_values().diff().max()))
        for column in categories:
            print(f"{column} training counts:", train[column].value_counts().to_dict())
            print(f"{column} clean levels:", sorted(later[column].unique()))

    return {
        "leaking_column": {"present": leaks, "column": LEAK if leaks else None},
        "unit_mixup": find_unit_mixup(numeric, train["feeder"]),
        "sentinel_value": {
            "present": bool(sentinel_count),
            "column": AC if sentinel_count else None,
            "value": SENTINEL if sentinel_count else None,
            "count": sentinel_count or None,
        },
        "duplicate_rows": {"present": bool(duplicates), "count": duplicates or None},
        "stuck_sensor": find_stuck_sensor(numeric, pd.to_datetime(train[config["date_column"]])),
        "target_typos": find_target_typos(train[target]),
        "spelling_variants": {
            "present": variants is not None,
            "column": variants,
            "true_levels": int(later[variants].nunique()) if variants else None,
        },
    }


def main():
    config = load_config()
    datasets = [pd.read_csv(config["data"][key]) for key in ("train", "later", "holdout")]
    issues = inspect_data(*datasets, config, show_evidence=True)
    print("\nFindings:")
    print(yaml.safe_dump({"data_issues": issues}, sort_keys=False), end="")


if __name__ == "__main__":
    main()
