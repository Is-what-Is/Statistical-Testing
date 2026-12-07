"""Generate the example datasets (fixed seed for reproducibility)."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
rng = np.random.default_rng(42)
r = lambda a: np.round(a, 1)
pd.DataFrame({"Group": np.repeat(["Control", "Treatment"], 20),
              "Measurement": r(np.r_[rng.normal(12, 2, 20), rng.normal(14, 2, 20)])}).to_csv(str(HERE / "two_groups.csv"), index=False)
pd.DataFrame({"Group": np.repeat(["A", "B", "C"], 15),
              "Measurement": r(np.r_[rng.normal(12, 2, 15), rng.normal(15, 2, 15), rng.normal(18, 2, 15)])}).to_csv(str(HERE / "three_groups.csv"), index=False)
fa = np.repeat(["Low", "High"], 24); fb = np.tile(np.repeat(["Control", "Treatment"], 12), 2)
y = 12 + 4 * (fa == "High") + 3 * (fb == "Treatment") + 2 * ((fa == "High") & (fb == "Treatment")) + rng.normal(0, 2, 48)
pd.DataFrame({"Factor A": fa, "Factor B": fb, "Measurement": r(y)}).to_csv(str(HERE / "two_factor.csv"), index=False)
before = rng.normal(12, 2, 20)
pd.DataFrame({"ID": range(1, 21), "Before": r(before), "After": r(before + rng.normal(1.5, 1.5, 20))}).to_csv(str(HERE / "paired.csv"), index=False)
base = rng.normal(12, 2, 18)
pd.DataFrame({"ID": range(1, 19), "Before": r(base), "During": r(base + rng.normal(1.5, 1, 18)),
              "After": r(base + rng.normal(3, 1.5, 18))}).to_csv(str(HERE / "repeated_measures.csv"), index=False)
