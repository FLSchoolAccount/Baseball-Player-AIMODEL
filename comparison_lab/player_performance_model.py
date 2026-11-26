"""PlayerPerformanceModelv1: the first named, versioned model from the comparison lab.

Definition (an equal-weight average, nothing tuned):
- When a Marcel-style projection exists for the stat (OPS, strikeout rate, ERA, WHIP, overall rating):
  the average of the Ridge forecast and the Marcel projection.
- When it does not (counts such as home runs, and salary): the average of the Ridge and Random Forest forecasts.
If you change this definition, bump the version in the name (PlayerPerformanceModelv2) so old results stay comparable.
"""
from .models import Model, build_model


class PlayerPerformanceModelv1(Model):
    def __init__(self, name, opts=None):
        super().__init__(name)
        self.opts = opts or {}

    def applies(self, spec):
        return True

    def _members(self, spec):
        return "blend:ridge+marcel" if spec.marcel else "blend:ridge+forest"

    def fit(self, train, spec):
        self.inner = build_model(self._members(spec), self.opts)
        self.inner.fit(train, spec)

    def predict(self, test, spec):
        return self.inner.predict(test, spec)
