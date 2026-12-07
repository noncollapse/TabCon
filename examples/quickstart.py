"""Run a small real-backbone inference example after installing checkpoints."""

import argparse
import numpy as np
from tabcon import TabConRegressor

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cuda")
parser.add_argument("--checkpoint-dir", default="checkpoints")
args = parser.parse_args()
rng = np.random.default_rng(42)
X = rng.normal(size=(64, 4)).astype("float32")
y = np.sin(X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0, 0.2, len(X))
X_query = rng.normal(size=(16, 4)).astype("float32")
model = TabConRegressor(args.checkpoint_dir, device=args.device)
intervals = model.fit(X, y).predict_interval(X_query, coverage=0.95)
assert intervals.shape == (16, 2)
assert np.isfinite(intervals).all() and (intervals[:, 0] <= intervals[:, 1]).all()
print("95% confidence intervals for the regression function:")
print(intervals[:5])
