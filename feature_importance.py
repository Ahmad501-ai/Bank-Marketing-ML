"""Run python feature_importance.py to rebuild both reports from the saved forest."""
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from prediction import LABELS, load_model
from preprocessing import INPUTS


def grouped_importance(model):
    """Sum mean decreases in impurity by original input, including derived columns."""
    columns = model.named_steps["preprocessing"].named_steps["columns"]
    weights = model.named_steps["classifier"].feature_importances_
    sources = {}
    for branch, transformer, fields in columns.transformers_:
        if branch == "remainder":
            continue
        indices = columns.output_indices_[branch]
        if branch == "cat":
            encoder = transformer.named_steps["onehot"]
            fields = np.repeat(fields, [len(group) for group in encoder.categories_])
        for index, field in zip(range(indices.start, indices.stop), fields, strict=True):
            sources[index] = "pdays" if field == "previously_contacted" else field

    if set(sources) != set(range(len(weights))) or set(sources.values()) != set(INPUTS):
        raise ValueError("Unexpected mapping between model columns and input fields")
    totals = pd.Series(weights).groupby(sources).sum().sort_values(ascending=False)
    if not np.isclose(totals.sum(), 1) or (totals < 0).any():
        raise ValueError("Invalid forest importance weights")
    return totals.rename_axis("feature").reset_index(name="importance")


def chart(table):
    top = table.head(10)
    peak = top.importance.max()
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="860" height="510" viewBox="0 0 860 510">',
        '<rect width="860" height="510" rx="14" fill="#f6f9fc"/>',
        '<g font-family="Arial, sans-serif" fill="#132f46">',
        '<text x="24" y="36" font-size="23" font-weight="bold">Top 10 inputs in the Random Forest</text>',
        '<text x="24" y="62" font-size="15">Share of total impurity reduction across all inputs</text>',
    ]
    for rank, row in enumerate(top.itertuples()):
        y = 85 + rank * 39
        width = 443 * row.importance / peak
        label = "Previous contact interval" if row.feature == "pdays" else LABELS[row.feature]
        color = "#00776e" if rank == 0 else "#2965ad"
        parts.extend([
            f'<text x="24" y="{y+16}" font-size="16">{escape(label)}</text>',
            f'<rect x="300" y="{y}" width="{width:.2f}" height="20" rx="4" fill="{color}"/>',
            f'<text x="834" y="{y+16}" font-size="16" text-anchor="end">{row.importance:.2%}</text>',
        ])
    parts.append('</g></svg>')
    return "".join(parts)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "reports"
    out.mkdir(exist_ok=True)
    table = grouped_importance(load_model())
    table.to_csv(out / "feature_importance.csv", index=False)
    (out / "feature_importance.svg").write_text(chart(table), encoding="utf-8")
