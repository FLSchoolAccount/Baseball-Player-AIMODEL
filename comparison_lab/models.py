"""Forecasting models. Add a model by writing a class and registering it in build_model()."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .features import base_columns, history_columns

MODEL_DESCRIPTIONS = {
    "previous": "Carry last season's value forward (no learning).",
    "marcel": "Marcel-style: seasons weighted 5/4/3 by playing time, regressed toward the league average. No age adjustment.",
    "ridge": "Ridge regression on last season's stats only.",
    "forest": "Random Forest on last season's stats only.",
    "hgb": "Gradient boosting on last season's stats only.",
    "ridge_history": "Ridge on last season's stats plus 3 seasons of history and the Marcel projection.",
    "forest_history": "Random Forest on the same history features.",
    "hgb_history": "Gradient boosting on the same history features.",
    "marcel_residual_ridge": "Marcel projection plus a Ridge model of what Marcel misses.",
    "marcel_residual_hgb": "Marcel projection plus a gradient-boosting model of what Marcel misses.",
    "blend:A+B": "Average of the listed models, e.g. blend:ridge+marcel.",
    "PlayerPerformanceModelv1": "Average of Ridge and the Marcel-style projection; where Marcel does not apply (counts, salary), Ridge and Random Forest.",
}


class Model:
    def __init__(self, name):
        self.name = name

    def applies(self, spec):
        return True


class Previous(Model):
    def fit(self, train, spec):
        pass

    def predict(self, test, spec):
        return test["Prev_" + spec.baseline].to_numpy(float)


class Marcel(Model):
    def applies(self, spec):
        return spec.marcel is not None

    def fit(self, train, spec):
        pass

    def predict(self, test, spec):
        return test["Marcel"].to_numpy(float)


class SklearnModel(Model):
    def __init__(self, name, factory, history=False):
        super().__init__(name)
        self.factory, self.history = factory, history

    def fit(self, train, spec):
        self.columns = history_columns(spec) if self.history else base_columns(spec)
        y = np.log(train.Actual) if spec.log_target else train.Actual
        self.estimator = self.factory()
        self.estimator.fit(train[self.columns], y)

    def predict(self, test, spec):
        values = self.estimator.predict(test[self.columns])
        return np.exp(values) if spec.log_target else values


class MarcelResidual(Model):
    def __init__(self, name, factory):
        super().__init__(name)
        self.factory = factory

    def applies(self, spec):
        return spec.marcel is not None

    def fit(self, train, spec):
        self.columns = history_columns(spec)
        self.estimator = self.factory()
        self.estimator.fit(train[self.columns], train.Actual - train.Marcel)

    def predict(self, test, spec):
        return test["Marcel"].to_numpy(float) + self.estimator.predict(test[self.columns])


class Blend(Model):
    def __init__(self, name, members):
        super().__init__(name)
        self.members = members

    def applies(self, spec):
        return all(m.applies(spec) for m in self.members)

    def fit(self, train, spec):
        for m in self.members:
            m.fit(train, spec)

    def predict(self, test, spec):
        return np.mean([m.predict(test, spec) for m in self.members], axis=0)


def _player_performance_v1(name, opts):
    from .player_performance_model import PlayerPerformanceModelv1
    return PlayerPerformanceModelv1(name, opts)


def build_model(name, opts=None):
    opts = opts or {}
    alpha, trees = opts.get("alpha", 10.0), opts.get("trees", 100)
    ridge = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))
    forest = lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
        n_estimators=trees, min_samples_leaf=10, max_depth=10, max_features=0.8, random_state=42, n_jobs=2))
    hgb = lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=40, random_state=42)
    if name.startswith("blend:"):
        parts = [p for p in name[6:].split("+") if p]
        if len(parts) < 2:
            raise ValueError("A blend needs at least two models, for example blend:ridge+marcel")
        return Blend(name, [build_model(p, opts) for p in parts])
    table = {
        "previous": lambda: Previous(name),
        "marcel": lambda: Marcel(name),
        "ridge": lambda: SklearnModel(name, ridge),
        "forest": lambda: SklearnModel(name, forest),
        "hgb": lambda: SklearnModel(name, hgb),
        "ridge_history": lambda: SklearnModel(name, ridge, history=True),
        "forest_history": lambda: SklearnModel(name, forest, history=True),
        "hgb_history": lambda: SklearnModel(name, hgb, history=True),
        "marcel_residual_ridge": lambda: MarcelResidual(name, ridge),
        "marcel_residual_hgb": lambda: MarcelResidual(name, hgb),
        "PlayerPerformanceModelv1": lambda: _player_performance_v1(name, opts),
    }
    if name not in table:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(table)} or blend:A+B")
    return table[name]()
