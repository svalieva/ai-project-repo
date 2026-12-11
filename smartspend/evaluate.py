"""One shared evaluation function. Every model is measured only with this."""
from . import CATEGORIES


def evaluate(y_true, y_pred, labels=CATEGORIES):
    """Return accuracy, macro-F1, per-class P/R/F1 and the confusion matrix.

    confusion[i][j] = how many examples of true class labels[i] were predicted
    as labels[j]. Macro-F1 averages F1 over classes that appear in y_true or
    y_pred, so every category counts equally regardless of its size.
    """
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    idx = {c: i for i, c in enumerate(labels)}
    k = len(labels)
    conf = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        conf[idx[t]][idx[p]] += 1

    correct = sum(conf[i][i] for i in range(k))
    per_class = {}
    f1s = []
    for i, c in enumerate(labels):
        tp = conf[i][i]
        fp = sum(conf[r][i] for r in range(k)) - tp
        fn = sum(conf[i]) - tp
        if tp + fp + fn == 0:          # class absent everywhere: skip it
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
        f1s.append(f1)

    return {
        "accuracy": correct / len(y_true),
        "macro_f1": sum(f1s) / len(f1s),
        "per_class": per_class,
        "confusion": conf,
        "labels": list(labels),
    }


def format_confusion(result):
    """Confusion matrix as a printable table (rows = true, columns = predicted)."""
    labels = result["labels"]
    short = [c[:5] for c in labels]
    lines = ["true \\ pred".ljust(14) + " ".join(s.rjust(5) for s in short)]
    for c, row in zip(labels, result["confusion"]):
        lines.append(c.ljust(14) + " ".join(str(v).rjust(5) for v in row))
    return "\n".join(lines)
