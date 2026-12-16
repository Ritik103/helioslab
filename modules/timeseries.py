"""Time-series helpers: rolling statistics, outlier flagging, correlation.

Functions here are inlined verbatim into generated scripts, so they use
only ``np`` and ``pd``.
"""

import numpy as np
import pandas as pd

OUTLIER_METHODS = {
    "zscore": "Z-score  (|z| > threshold)",
    "iqr": "IQR  (outside Q1 - k·IQR, Q3 + k·IQR)",
    "rolling_zscore": "Rolling Z-score  (local, for drifting signals)",
}


def flag_outliers(values, method="zscore", threshold=3.0, window=25):
    """Return a boolean array, True where a value is an outlier.

    zscore          |x - mean| / std > threshold
    iqr             x < Q1 - threshold*IQR or x > Q3 + threshold*IQR (threshold ~1.5)
    rolling_zscore  z computed against a centred rolling mean/std of ``window`` points
    NaNs are never flagged.
    """
    x = pd.Series(np.asarray(values, dtype=float))
    if method == "zscore":
        std = x.std()
        if not std or np.isnan(std):
            return np.zeros(len(x), dtype=bool)
        flags = ((x - x.mean()).abs() / std) > threshold
    elif method == "iqr":
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        iqr = q3 - q1
        flags = (x < q1 - threshold * iqr) | (x > q3 + threshold * iqr)
    elif method == "rolling_zscore":
        window = max(3, int(window))
        mean = x.rolling(window, center=True, min_periods=3).mean()
        std = x.rolling(window, center=True, min_periods=3).std()
        flags = ((x - mean).abs() / std.replace(0, np.nan)) > threshold
    else:
        raise ValueError("Unknown outlier method: %s" % method)
    return flags.fillna(False).to_numpy(dtype=bool)


def rolling_stats(values, window=12, center=True):
    """Rolling mean and standard deviation as two arrays."""
    x = pd.Series(np.asarray(values, dtype=float))
    window = max(2, int(window))
    r = x.rolling(window, center=center, min_periods=max(1, window // 2))
    return r.mean().to_numpy(), r.std().to_numpy()


def correlation_matrix(df, columns, method="pearson"):
    """Pearson or Spearman correlation matrix of the chosen numeric columns."""
    return df[list(columns)].apply(pd.to_numeric, errors="coerce").corr(method=method)


def flagged_table(df, flags, time_column=None, value_column=None):
    """Rows that were flagged, keeping the time and value columns first."""
    out = df.loc[np.asarray(flags, dtype=bool)]
    cols = [c for c in (time_column, value_column) if c is not None and c in out.columns]
    rest = [c for c in out.columns if c not in cols]
    return out[cols + rest]
