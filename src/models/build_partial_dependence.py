"""Save the partial-dependence curves for the app as a CSV.

Run once from the repo root (needs scikit-learn, as the notebooks do):

    python src/models/build_partial_dependence.py

It reproduces the figure in Notebooks/06_final_model_eval.ipynb (top three numeric
features, 3,000 sampled 118th-Congress bills, average predicted P(law)) but saves the
numbers, so the app can draw the charts in its own style.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence

from model_setup import NUM, ROOT, SEED, X_test      # same data and settings as the notebooks

RES = ROOT / "results"

_bundle = joblib.load(RES / "final_model.joblib")
final_pipe = _bundle["pipeline"] if isinstance(_bundle, dict) else _bundle
imp = pd.read_csv(RES / "permutation_importance.csv")
top_num = [f for f in imp["feature"] if f in NUM][:3]
X_pdp = X_test.sample(3000, random_state=SEED).astype({f: float for f in top_num})
law_idx = list(final_pipe.classes_).index(3)

rows = []
for f in top_num:
    r = partial_dependence(final_pipe, X_pdp, features=[f], kind="average",
                           response_method="predict_proba", grid_resolution=100)
    grid = np.asarray(r["grid_values"][0] if "grid_values" in r else r["values"][0])
    avg = np.asarray(r["average"])
    avg = avg[law_idx] if avg.ndim == 2 else avg          # one row per class -> keep "became law"
    rows += [{"feature": f, "kind": "curve", "x": x, "y": y} for x, y in zip(grid, avg)]
    # tick marks: deciles of the feature, to show where most bills fall
    rows += [{"feature": f, "kind": "decile", "x": float(q), "y": np.nan}
             for q in np.percentile(X_pdp[f], np.arange(10, 100, 10))]

out = pd.DataFrame(rows)
out.to_csv(RES / "partial_dependence.csv", index=False)
print("saved", RES / "partial_dependence.csv", "for", top_num, "-", len(out), "rows")
