"""Prepare the 35 official CTR23 fold-0 designs with a fitted CatBoost teacher."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import openml
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.preprocessing import OneHotEncoder

from tabcon.data.scm_generator import NOISE_REGIMES, NOISE_WEIGHTS, _rng, _sample_noise
from tabcon.evaluation.cc18 import deterministic_numeric_view

TEACHER_SEED = 20261108
# OpenML suite 353, sorted by task ID.
TASKS = {
    361234: "abalone",
    361235: "airfoil",
    361236: "auction_verification",
    361237: "concrete",
    361241: "protein_structure",
    361242: "superconductivity",
    361243: "geographical_origin_of_music",
    361244: "solar_flare",
    361247: "naval_propulsion_plant",
    361249: "white_wine",
    361250: "red_wine",
    361251: "grid_stability",
    361252: "video_transcoding",
    361253: "wave_energy",
    361254: "sarcos",
    361255: "california_housing",
    361256: "cpu_activity",
    361257: "diamonds",
    361258: "kin8nm",
    361259: "pumadyn32nh",
    361260: "miami_housing",
    361261: "cps88wages",
    361264: "socmob",
    361266: "kings_county",
    361267: "brazilian_houses",
    361268: "fps_benchmark",
    361269: "health_insurance",
    361272: "fifa",
    361616: "moneyball",
    361617: "energy_efficiency",
    361618: "forest_fires",
    361619: "student_performance_por",
    361621: "qsar_fish",
    361622: "cars",
    361623: "space_ga",
}


def encode_covariates(raw, train, test):
    """Keep CatBoost categories and fit the numeric evaluation encoding on train only."""
    frame = raw.copy()
    categorical = []
    context, query = [], []
    for col in raw.columns:
        if not pd.api.types.is_numeric_dtype(raw[col]):
            frame[col] = raw[col].astype("string").fillna("__MISSING__").astype(str)
            categorical.append(col)
            continue
        frame[col] = (
            pd.to_numeric(raw[col]).astype(float).replace([np.inf, -np.inf], np.nan)
        )
        values = frame[col].to_numpy(float)
        median = (
            np.nanmedian(values[train]) if np.isfinite(values[train]).any() else 0.0
        )
        context.append(np.nan_to_num(values[train], nan=median)[:, None])
        query.append(np.nan_to_num(values[test], nan=median)[:, None])
        if np.isnan(values[train]).any():
            context.append(np.isnan(values[train])[:, None])
            query.append(np.isnan(values[test])[:, None])
    if categorical:
        encoder = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32
        )
        context.append(encoder.fit_transform(frame.iloc[train][categorical]))
        query.append(encoder.transform(frame.iloc[test][categorical]))
    return (
        frame,
        categorical,
        np.column_stack(context).astype("f4"),
        np.column_stack(query).astype("f4"),
    )


def noisy_context(raw_train, mu, task_id):
    rng = _rng(990001 + 410000 + 1000003 * task_id, 5)
    regime = str(rng.choice(NOISE_REGIMES, p=NOISE_WEIGHTS))
    numeric = (
        deterministic_numeric_view(raw_train)
        if regime == "heteroscedastic"
        else np.empty((len(mu), 0))
    )
    noise, _ = _sample_noise(rng, numeric, regime, float(np.std(mu)))
    return mu + noise, regime


def fit_design(raw, y, train, test, task_id, threads):
    frame, cats, xc, xq = encode_covariates(raw, train, test)
    order = np.random.default_rng([TEACHER_SEED, task_id, 701]).permutation(train)
    n_valid = max(1, round(0.2 * len(train)))
    valid, fit = order[:n_valid], order[n_valid:]
    params = dict(
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        random_seed=TEACHER_SEED,
        thread_count=threads,
        verbose=False,
        allow_writing_files=False,
        cat_features=cats,
    )
    selector = CatBoostRegressor(iterations=2000, **params)
    selector.fit(
        frame.iloc[fit],
        y[fit],
        eval_set=(frame.iloc[valid], y[valid]),
        early_stopping_rounds=100,
        use_best_model=True,
    )
    trees = max(1, selector.get_best_iteration() + 1)
    teacher = CatBoostRegressor(iterations=trees, **params)
    teacher.fit(frame.iloc[train], y[train])
    mu = teacher.predict(frame.iloc[train], thread_count=threads)
    truth = teacher.predict(frame.iloc[test], thread_count=threads)
    yc, regime = noisy_context(raw.iloc[train], mu, task_id)
    return dict(
        xc=xc,
        xq=xq,
        yc=yc,
        truth=truth,
        train_ids=train,
        test_ids=test,
        task_id=task_id,
        teacher_trees=trees,
        noise_regime=regime,
    )


def official_fold_zero(n_rows):
    """Reproduce CTR23 repeat 0 with Java Collections.shuffle and Random(0).

    The first of ten folds gets ceil(n_rows / 10) rows. Both slices keep
    the shuffle order used in the official CTR23 task split files.
    """
    order = np.arange(n_rows, dtype=np.int64)
    multiplier = 0x5DEECE66D
    mask = (1 << 48) - 1
    state = multiplier  # java.util.Random scrambles the initial seed with XOR.
    for bound in range(n_rows, 1, -1):
        # Java Random.nextInt(bound), including its rejection of biased draws.
        while True:
            state = (state * multiplier + 11) & mask
            bits = state >> 17
            if bound & (bound - 1) == 0:
                index = (bound * bits) >> 31
                break
            index = bits % bound
            if bits - index + bound - 1 < 1 << 31:
                break
        order[bound - 1], order[index] = order[index], order[bound - 1]
    n_test = (n_rows + 9) // 10
    return order[n_test:], order[:n_test]


def prepare(task_id, output_dir, threads):
    path = output_dir / f"{task_id}.npz"
    if path.exists():
        with np.load(path) as cached:
            if int(cached["task_id"]) != task_id:
                raise ValueError(f"Unexpected task in {path}")
        return
    task = openml.tasks.get_task(task_id, download_splits=False)
    dataset = openml.datasets.get_dataset(task.dataset_id, download_data=False)
    raw, y, _, _ = dataset.get_data(dataset_format="dataframe", target=task.target_name)
    train, test = official_fold_zero(len(raw))
    design = fit_design(
        raw, pd.to_numeric(y).to_numpy(float), train, test, task_id, threads
    )
    with NamedTemporaryFile(dir=output_dir, suffix=".npz", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        np.savez_compressed(temporary, **design)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/ctr23"))
    parser.add_argument(
        "--task-ids", type=int, nargs="+", choices=TASKS, default=list(TASKS)
    )
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for task_id in args.task_ids:
        prepare(task_id, args.output_dir, args.threads)
        print(f"Prepared {TASKS[task_id]} ({task_id})", flush=True)


if __name__ == "__main__":
    main()
