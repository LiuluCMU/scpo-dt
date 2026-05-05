from __future__ import annotations

import time

import numpy as np
import torch
from torch import Tensor

from scpo_dt._registry import register
from scpo_dt.baselines._base import BaselineFit, BaselineSpec, baseline_metric_block, conformal_radius, conformal_split


def _to_numpy(x: Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def _flatten_targets(t: Tensor) -> np.ndarray:
    return _to_numpy(t).reshape(t.shape[0], -1)


class _ClassicalBaseline:
    def __init__(self, spec: BaselineSpec, builder) -> None:
        self.spec = spec
        self._builder = builder

    def fit_and_predict(self, train_features: Tensor, train_targets: Tensor, test_features: Tensor, test_targets: Tensor, seed: int) -> BaselineFit:
        start = time.time()
        fit_x, fit_y, cal_x, cal_y = conformal_split(train_features, train_targets, fraction=0.3, seed=seed)
        regressor = self._builder(seed)
        regressor.fit(_to_numpy(fit_x), _flatten_targets(fit_y))
        cal_pred = torch.from_numpy(np.asarray(regressor.predict(_to_numpy(cal_x)), dtype=np.float32)).reshape(cal_y.shape)
        radius = conformal_radius(cal_pred, cal_y, alpha=0.1)
        test_pred = torch.from_numpy(np.asarray(regressor.predict(_to_numpy(test_features)), dtype=np.float32)).reshape(test_targets.shape)
        lower = test_pred - radius
        upper = test_pred + radius
        metrics = baseline_metric_block(test_pred, test_targets, lower, upper, time.time() - start)
        return BaselineFit(predictions=test_pred, intervals_lower=lower, intervals_upper=upper, metrics=metrics, seed=seed)


def _build_random_forest(seed: int):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=120, max_depth=None, n_jobs=1, random_state=seed)


def _build_xgboost(seed: int):
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=180, max_depth=6, learning_rate=0.08, random_state=seed, verbosity=0, tree_method="hist", n_jobs=1)


def _build_svm_rbf(seed: int):
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.svm import SVR
    return MultiOutputRegressor(SVR(kernel="rbf", C=4.0, gamma="scale"))


@register("baseline", "random_forest")
class RandomForest(_ClassicalBaseline):
    def __init__(self) -> None:
        super().__init__(BaselineSpec("random_forest", "Classical"), _build_random_forest)


@register("baseline", "xgboost")
class XGBoost(_ClassicalBaseline):
    def __init__(self) -> None:
        super().__init__(BaselineSpec("xgboost", "Classical"), _build_xgboost)


@register("baseline", "svm_rbf")
class SvmRbf(_ClassicalBaseline):
    def __init__(self) -> None:
        super().__init__(BaselineSpec("svm_rbf", "Classical"), _build_svm_rbf)
