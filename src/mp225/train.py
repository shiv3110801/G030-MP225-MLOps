"""Run the MP225 pipeline from the original datasets to the champion export."""

import argparse
import hashlib
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .audit import inspect_data, load_config
from .clean import clean_train


def read_versioned_csv(filename):
    path = Path(filename)
    with path.with_suffix(".csv.dvc").open(encoding="utf-8") as stream:
        pointer = yaml.safe_load(stream)["outs"][0]
    data = path.read_bytes()
    if hashlib.md5(data, usedforsecurity=False).hexdigest() != pointer["md5"]:
        raise ValueError(f"{path} does not match its DVC pointer. Copy it again from the assignment.")
    return pd.read_csv(path), hashlib.sha256(data).hexdigest()


def make_model(numeric, categories, alpha):
    preprocess = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
    ])
    return make_pipeline(preprocess, Ridge(alpha=alpha))


def psi(reference, current, bins):
    """Compare proportions in bins defined by the reference quantiles."""
    reference = reference.dropna().to_numpy()
    current = current.dropna().to_numpy()
    interior = np.unique(np.quantile(reference, np.arange(1, bins) / bins))
    # Keep the edge bins open so values beyond the training range are counted.
    edges = np.r_[-np.inf, interior, np.inf]
    observed = np.histogram(current, bins=edges)[0] / len(current)
    expected = np.histogram(reference, bins=edges)[0] / len(reference)
    observed, expected = np.maximum(observed, 1e-6), np.maximum(expected, 1e-6)
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def run(config, database):
    paths = config["data"]
    train, data_hash = read_versioned_csv(paths["train"])
    later, _ = read_versioned_csv(paths["later"])
    holdout = pd.read_csv(paths["holdout"])
    issues = inspect_data(train, later, holdout, config)
    date, target, identifier = config["date_column"], config["target"], config["id_column"]
    features, categories = config["features"], config["categorical_features"]
    numeric = [feature for feature in features if feature not in categories]
    train = clean_train(train).sort_values(date, kind="stable")
    later[date] = pd.to_datetime(later[date])
    later = later.sort_values(date, kind="stable").reset_index(drop=True)

    # Keep every record from the same January–June date in the same partition.
    split_row = int(len(train) * (1 - config["model"]["validation_fraction"]))
    cutoff = train[date].iloc[split_row]
    fit = train[train[date] < cutoff]
    validation = train[train[date] >= cutoff]
    track = config["tracking"]
    experiment, model_name = track["experiment_name"], track["registered_model_name"]
    monitor = config["monitoring"]

    mlflow.set_tracking_uri(f"sqlite:///{database.as_posix()}")
    mlflow.set_experiment(experiment)
    candidates = {}
    for alpha in config["model"]["ridge_alphas"]:
        model = make_model(numeric, categories, alpha)
        with mlflow.start_run(run_name=f"ridge-alpha-{alpha}"):
            mlflow.log_params({"data_sha256": data_hash, "ridge_alpha": alpha})
            model.fit(fit[features], fit[target])
            score = float(mean_absolute_error(validation[target], model.predict(validation[features])))
            mlflow.log_metric("mae_validation", score)
            candidates[alpha] = score
    alpha = min(candidates, key=candidates.get)

    v1 = make_model(numeric, categories, alpha)
    with mlflow.start_run(run_name="v1-january-june") as v1_run:
        mlflow.log_params({"data_sha256": data_hash, "ridge_alpha": alpha, "training_rows": len(train)})
        mlflow.log_metric("mae_validation", candidates[alpha])
        v1.fit(train[features], train[target])
        v1_info = mlflow.sklearn.log_model(
            v1, name="v1", registered_model_name=model_name, serialization_format="cloudpickle"
        )
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(model_name, "champion", v1_info.registered_model_version)

    drift = {feature: psi(train[feature], later[feature], monitor["psi_bins"]) for feature in numeric}
    target_psi = psi(train[target], later[target], monitor["psi_bins"])
    later_errors = later.assign(error=(later[target] - v1.predict(later[features])).abs())
    group_mae = later_errors.groupby("feeder")["error"].mean().to_dict()
    split = int(len(later) * monitor["later_train_fraction"])
    later_fit, check = later.iloc[:split], later.iloc[split:]
    combined = pd.concat([train, later_fit], ignore_index=True)
    v1_mae = float(mean_absolute_error(check[target], v1.predict(check[features])))

    v2 = make_model(numeric, categories, alpha)
    with mlflow.start_run(run_name="v2-retrained"):
        mlflow.log_params({
            "data_sha256": data_hash,
            "ridge_alpha": alpha,
            "later_fit_rows": len(later_fit),
            "later_check_rows": len(check),
        })
        v2.fit(combined[features], combined[target])
        v2_mae = float(mean_absolute_error(check[target], v2.predict(check[features])))
        mlflow.log_metrics({
            "mae_v1_on_check": v1_mae,
            "mae_v2_on_check": v2_mae,
            **{f"psi_{key}": value for key, value in drift.items()},
            f"psi_{target}": target_psi,
        })
        v2_info = mlflow.sklearn.log_model(
            v2, name="v2", registered_model_name=model_name, serialization_format="cloudpickle"
        )
    promote = v1_mae > 0 and v2_mae <= v1_mae * (1 - monitor["min_mae_improvement"])
    if promote:
        client.set_registered_model_alias(model_name, "champion", v2_info.registered_model_version)
    version = client.get_model_version_by_alias(model_name, "champion").version
    champion = mlflow.sklearn.load_model(f"models:/{model_name}@champion")

    output_paths = {key: Path(path) for key, path in config["outputs"].items()}
    for path in output_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion, output_paths["champion"])
    pd.DataFrame({
        identifier: holdout[identifier],
        "prediction": champion.predict(holdout[features]),
    }).to_csv(output_paths["predictions"], index=False, lineterminator="\n")

    findings_path = output_paths["findings"]
    with findings_path.open(encoding="utf-8") as stream:
        findings = yaml.safe_load(stream)
    findings["data_issues"] = issues
    findings["tracking"] = {
        "experiment_name": experiment,
        "best_run_id": v1_run.info.run_id,
        "registered_model_name": model_name,
        "champion_version": int(version),
    }
    findings["monitoring"] = {
        "psi": drift,
        "most_drifted_feature": max(drift, key=drift.get),
        "mae_by_group": group_mae,
        "worst_served_group": max(group_mae, key=group_mae.get),
        "mae_v1_on_check": v1_mae,
        "mae_v2_on_check": v2_mae,
        "decision": "promote" if promote else "keep",
    }
    with findings_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(findings, stream, sort_keys=False)
    print(f"v1 MAE {v1_mae:.2f} kWh vs v2 MAE {v2_mae:.2f} kWh on {len(check)} later rows")
    print(f"Target PSI: {target_psi:.3f}; champion v{version}; {len(holdout)} holdout predictions")


def main():
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=config["tracking"]["database"], type=Path)
    args = parser.parse_args()
    if args.database.exists():
        parser.error(f"{args.database} already exists. Pass --database with a fresh filename.")
    run(config, args.database)


if __name__ == "__main__":
    main()
