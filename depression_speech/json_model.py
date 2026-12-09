"""A compact, JSON-backed forest estimator.

The trained model is a scikit-learn ``Pipeline(SimpleImputer, RandomForestRegressor)``
serialised to ``artifacts/model_bundle.joblib``. The same fitted forest is also
exported to plain JSON (``vercel/model.json``) so that a serverless function can
run inference without scikit-learn.

If the binary bundle is missing (for example a checkout without the multi-gigabyte
DAIC-WOZ corpus, where retraining is impossible) the forest can be rebuilt from
that JSON export. This module provides the estimator used for that purpose: it
evaluates the exported trees with NumPy and applies the stored median-imputation
statistics, which reproduces the original sklearn predictions exactly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def _as_array(values: Sequence[float], dtype) -> np.ndarray:
    return np.asarray(values, dtype=dtype)


class JsonForestRegressor:
    """Read-only stand-in for the fitted ``Pipeline`` saved during training.

    Only ``predict`` is implemented, which is all the inference path uses.
    Attributes mirror what the training bundle exposes so that downstream
    code (validation, reporting) can inspect the estimator.
    """

    def __init__(self, trees: Sequence[dict], statistics: Sequence[float | None],
                 feature_names: Sequence[str], n_features_in: int | None = None):
        if not trees:
            raise ValueError("JSON forest contains no trees")
        self.feature_names = [str(n) for n in feature_names]
        # Trees are stored as tuples of compact numpy arrays for fast traversal.
        self.trees_ = tuple(
            (
                _as_array(t["feature"], np.int32),
                _as_array(t["threshold"], np.float64),
                _as_array(t["left"], np.int32),
                _as_array(t["right"], np.int32),
                _as_array(t["value"], np.float64),
            )
            for t in trees
        )
        # A column with no finite value has no median; fall back to 0.0 the way
        # the export does, so both code paths agree.
        self.statistics_ = np.asarray(
            [0.0 if s is None or not np.isfinite(s) else float(s) for s in statistics],
            dtype=np.float64,
        )
        self.n_features_in_ = int(n_features_in or len(self.feature_names))
        if self.statistics_.shape[0] != len(self.feature_names):
            raise ValueError(
                f"imputer statistics ({self.statistics_.shape[0]}) do not match "
                f"feature count ({len(self.feature_names)})"
            )

    # -- inference ---------------------------------------------------------
    def predict(self, X) -> np.ndarray:
        rows = self._matrix(X)
        out = np.empty(rows.shape[0], dtype=np.float64)
        for i, row in enumerate(rows):
            out[i] = self._predict_row(row)
        return out

    def _matrix(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            # Column order is part of the contract: reindex by name, never by
            # position, so a reordered frame cannot silently change the result.
            X = X.reindex(columns=self.feature_names).to_numpy(dtype=np.float64)
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"expected {len(self.feature_names)} features, got {arr.shape[1]}"
            )
        # Both NaN and +/-inf are replaced by the training medians, matching
        # the fitted SimpleImputer.
        bad = ~np.isfinite(arr)
        if bad.any():
            arr = np.where(bad, self.statistics_[np.newaxis, :], arr)
        return arr

    def _predict_row(self, row: np.ndarray) -> float:
        total = 0.0
        for feature, threshold, left, right, value in self.trees_:
            node = 0
            # -1 in ``left`` marks a leaf; internal nodes always have children.
            while left[node] != -1:
                node = left[node] if row[feature[node]] <= threshold[node] else right[node]
            total += value[node]
        return total / len(self.trees_)

    # -- introspection -----------------------------------------------------
    def get_params(self, deep: bool = True) -> dict:
        """Minimal scikit-learn style params (used by nothing critical)."""
        return {"feature_names": list(self.feature_names)}

    @property
    def n_trees(self) -> int:
        return len(self.trees_)


class JsonPipeline:
    """Replay of an exported pipeline, whatever its final estimator is.

    Reads the ``vercel/model.json`` written by ``vercel/export_model.py`` and
    reproduces its output with NumPy only: median imputation, standardisation,
    optional ``SelectKBest`` indices, and then either forest traversal or a
    dot product with the fitted coefficients.

    This is what keeps the application usable on a machine that has the JSON
    export but neither the training corpus nor a pickled sklearn bundle.
    """

    def __init__(self, export: dict):
        if "feature_names" not in export:
            raise ValueError("export is missing 'feature_names'")
        self.feature_names = [str(n) for n in export["feature_names"]]
        self._steps: list = []
        for step in export.get("steps", []):
            kind = step["kind"]
            if kind == "impute":
                self._steps.append(("impute", np.asarray(
                    [0.0 if s is None else float(s) for s in step["statistics"]],
                    dtype=np.float64)))
            elif kind == "scale":
                self._steps.append(("scale", np.asarray(step["mean"], dtype=np.float64),
                                    np.asarray(step["scale"], dtype=np.float64)))
            elif kind == "select":
                self._steps.append(("select",
                                    np.asarray(step["indices"], dtype=np.int64)))
            else:
                raise ValueError(f"unsupported exported step: {kind}")

        model = export.get("model") or {}
        self.kind = model.get("kind")
        if self.kind == "forest":
            self.trees_ = tuple(
                (_as_array(t["feature"], np.int32),
                 _as_array(t["threshold"], np.float64),
                 _as_array(t["left"], np.int32),
                 _as_array(t["right"], np.int32),
                 _as_array(t["value"], np.float64))
                for t in model["trees"])
            self.coef_ = None
        elif self.kind == "linear":
            self.coef_ = np.asarray(model["coef"], dtype=np.float64)
            self.intercept_ = float(model["intercept"])
            self.trees_ = ()
        else:
            raise ValueError(f"unsupported exported estimator: {self.kind}")
        self.n_features_in_ = len(self.feature_names)

    # -- inference ---------------------------------------------------------
    def predict(self, X) -> np.ndarray:
        rows = self._matrix(X)
        if self.kind == "linear":
            return rows @ self.coef_ + self.intercept_
        return np.asarray([self._predict_row(row) for row in rows], dtype=np.float64)

    def _matrix(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X = X.reindex(columns=self.feature_names).to_numpy(dtype=np.float64)
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"expected {len(self.feature_names)} features, got {arr.shape[1]}")
        for step in self._steps:
            if step[0] == "impute":
                arr = np.where(np.isfinite(arr), arr, step[1])
            elif step[0] == "scale":
                arr = (arr - step[1]) / step[2]
            elif step[0] == "select":
                arr = arr[:, step[1]]
        return arr

    def _predict_row(self, row: np.ndarray) -> float:
        total = 0.0
        for feature, threshold, left, right, value in self.trees_:
            node = 0
            while left[node] != -1:
                node = left[node] if row[feature[node]] <= threshold[node] else right[node]
            total += value[node]
        return total / len(self.trees_)

    # -- introspection -----------------------------------------------------
    @property
    def n_trees(self) -> int:
        return len(self.trees_)

    @property
    def n_parameters(self) -> int:
        return int(self.coef_.size) if self.coef_ is not None else self.n_trees

    def get_params(self, deep: bool = True) -> dict:
        return {"feature_names": list(self.feature_names)}


def load_export(path: str | Path) -> JsonPipeline:
    """Build a :class:`JsonPipeline` from an exported ``model.json``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return JsonPipeline(payload)
