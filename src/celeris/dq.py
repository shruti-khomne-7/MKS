"""Change log and profiling helpers used to build the data-quality report."""
import re
import pandas as pd


class ChangeLog:
    """Collects one record per data change: file, column, issue_type, record_id, old, new, rule."""

    def __init__(self):
        self.rows = []

    def add(self, file, column, issue_type, record_id, old, new, rule, severity="error"):
        self.rows.append(dict(file=file, column=column, issue_type=issue_type, record_id=str(record_id),
                              old_value=None if old is None else str(old),
                              new_value=None if new is None else str(new), rule=rule, severity=severity))

    def add_many(self, file, column, issue_type, ids, olds, news, rule, severity="error"):
        for i, o, n in zip(ids, olds, news):
            self.add(file, column, issue_type, i, o, n, rule, severity)

    def frame(self):
        cols = ["file", "column", "issue_type", "record_id", "old_value", "new_value", "rule", "severity"]
        return pd.DataFrame(self.rows, columns=cols)


def shape(s: str) -> str:
    """Pattern of a value: digits -> 9, letters -> a. Reveals format variants."""
    return re.sub(r"[A-Za-z]", "a", re.sub(r"\d", "9", s))


def profile(df: pd.DataFrame, max_patterns: int = 8) -> dict:
    out = {"rows": int(len(df)), "columns": {}}
    for c in df.columns:
        s = df[c].astype(str)
        blanks = int((s.str.strip().isin(["", "nan", "None", "<NA>"])).sum())
        pats = s.map(shape).value_counts().head(max_patterns)
        out["columns"][c] = {"distinct": int(s.nunique()), "blanks": blanks,
                             "patterns": {k: int(v) for k, v in pats.items()}}
    return out
