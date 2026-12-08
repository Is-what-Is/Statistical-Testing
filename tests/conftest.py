"""Shared pytest fixtures.

Fixtures defined here are available to every test file automatically. The
datasets are deterministic (built from quantiles or fixed random seeds) so the
tests give the same result every time.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats


def normal_quantiles(n: int, mean: float = 0.0, sd: float = 1.0) -> np.ndarray:
    """Return n values with an almost perfectly normal shape."""
    return stats.norm.ppf(np.linspace(0.02, 0.98, n), loc=mean, scale=sd)


def skewed_quantiles(n: int, scale: float = 1.0) -> np.ndarray:
    """Return n values with a strongly right-skewed (exponential) shape."""
    return stats.expon.ppf(np.linspace(0.02, 0.98, n), scale=scale)


@pytest.fixture
def two_group_data() -> pd.DataFrame:
    """Two normal groups of 20 with equal spread; Treatment is higher."""
    return pd.DataFrame({
        "Group": ["Control"] * 20 + ["Treatment"] * 20,
        "Measurement": np.r_[normal_quantiles(20, 10, 2), normal_quantiles(20, 13, 2)],
    })


@pytest.fixture
def three_group_data() -> pd.DataFrame:
    """Three normal groups of 15 with equal spread and different means."""
    return pd.DataFrame({
        "Group": np.repeat(["A", "B", "C"], 15),
        "Measurement": np.r_[normal_quantiles(15, 10, 2), normal_quantiles(15, 12, 2),
                             normal_quantiles(15, 16, 2)],
    })


@pytest.fixture
def two_factor_data() -> pd.DataFrame:
    """Balanced 2 x 2 design, 10 per cell, with a main effect of Factor A only."""
    rng = np.random.default_rng(0)
    factor_a = np.repeat(["Low", "High"], 20)
    factor_b = np.tile(np.repeat(["Control", "Treatment"], 10), 2)
    measurement = 10 + 5 * (factor_a == "High") + rng.normal(0, 1, 40)
    return pd.DataFrame({"Factor A": factor_a, "Factor B": factor_b, "Measurement": measurement})


@pytest.fixture
def paired_data() -> pd.DataFrame:
    """Wide-format paired data: 15 participants, After is higher than Before."""
    rng = np.random.default_rng(1)
    before = rng.normal(12, 2, 15)
    return pd.DataFrame({"ID": range(1, 16), "Before": before,
                         "After": before + normal_quantiles(15, 1.5, 1)})


@pytest.fixture
def repeated_data() -> pd.DataFrame:
    """Wide-format repeated measures: 12 participants, 3 occasions, rising means."""
    rng = np.random.default_rng(2)
    base = rng.normal(12, 2, 12)
    return pd.DataFrame({
        "ID": range(1, 13),
        "Before": base + rng.normal(0, 1, 12),
        "During": base + 1 + rng.normal(0, 1, 12),
        "After": base + 2 + rng.normal(0, 1, 12),
    })


@pytest.fixture
def write_csv(tmp_path):
    """Factory fixture: write a DataFrame (or raw text) to a CSV in tmp_path."""
    def _write(content, name: str = "data.csv"):
        path = tmp_path / name
        if isinstance(content, pd.DataFrame):
            content.to_csv(path, index=False)
        else:
            path.write_text(content)
        return path
    return _write


@pytest.fixture
def mock_input(monkeypatch):
    """Factory fixture: replace input() with a scripted list of answers.

    Returns a list that records every prompt shown, so tests can inspect them.
    Running out of answers raises StopIteration, which makes an unexpected
    extra question fail the test instead of hanging.
    """
    prompts = []

    def _set(answers):
        responses = iter(answers)

        def fake_input(prompt=""):
            prompts.append(prompt)
            return next(responses)

        monkeypatch.setattr("builtins.input", fake_input)
        return prompts

    return _set
