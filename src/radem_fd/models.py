"""ML models (NOTES.md §7). Trained on SYNTHETIC labelled windows, tested on real expert labels.

Planned:
- M1: gradient boosting / random forest on `features.window_features` (scikit-learn).
- M2: 1D CNN on multi-channel windows (PyTorch), output P(onset in window) (+ onset regression).
"""


def build_gbm(seed: int = 42):
    """M1 baseline classifier."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                          class_weight="balanced", random_state=seed)


# TODO (M2): class CNN1D(torch.nn.Module) ...
