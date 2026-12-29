"""Compare held-out errors and distinguish presence from composition."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from scripts.paths import COMPOSITION_CSV, IMPORTANCE_CSV
from scripts.predict_presence import MODELS, iter_folds, iter_samples, load_data


def compute_importance(frame, label):
    fields = MODELS["extended"]
    y = frame.seen.to_numpy()
    errors = {}
    splits = list(iter_folds(frame, label))
    for omit in ["none", *fields]:
        x = frame[[f for f in fields if f != omit]].to_numpy(dtype=float)
        predictions = np.full(len(frame), np.nan)
        for train, test in splits:
            model = LogisticRegression().fit(x[train], y[train])
            predictions[test] = model.predict_proba(x[test])[:, 1]
        if not np.isfinite(predictions).all():
            raise ValueError("Missing held-out prediction")
        errors[omit] = np.square(y - predictions).mean()
    for field, error in errors.items():
        yield dict(
            omitted=field, brier=error, increase_pct=100 * (error / errors["none"] - 1)
        )


def compute_composition(frame):
    crowd = frame.person_count + frame.rider_count
    if not (crowd >= 1).all():
        raise ValueError("Expected a positive independent crowd count")
    total = frame.women_count.sum() + frame.men_count.sum()
    share = frame.women_count.sum() / total if total else np.nan
    bins = pd.cut(crowd, [0, 3, 7, np.inf], labels=["1-3", "4-7", "8+"])
    for group, rows in frame.groupby(bins, observed=True):
        women = rows.women_count.sum()
        classified = women + rows.men_count.sum()
        # Preserve the actual number classified in each photo, including zeros.
        expected = 1 - (1 - share) ** (rows.women_count + rows.men_count)
        yield dict(
            constant_share_presence_pct=100 * expected.mean(),
            people=group,
            photos=len(rows),
            positive=rows.seen.sum(),
            presence_pct=100 * rows.seen.mean(),
            women=women,
            classified=classified,
            female_pct=100 * women / classified if classified else np.nan,
        )


if __name__ == "__main__":
    data = load_data()
    for analysis, out_path in [
        (compute_importance, IMPORTANCE_CSV),
        (compute_composition, COMPOSITION_CSV),
    ]:
        results = []
        for sample, frame in iter_samples(data):
            rows = (
                compute_importance(frame, sample)
                if analysis is compute_importance
                else compute_composition(frame)
            )
            results.extend(dict(sample=sample, **r) for r in rows)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(results).to_csv(out_path, index=False, float_format="%.6f")
