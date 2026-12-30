"""
Baseline fault detection models for network telemetry.

Models included:
1. Rule-based detector (threshold-based)
2. Logistic Regression (baseline classifier)
3. Random Forest (ensemble classifier)
4. XGBoost (gradient boosting classifier)
5. Isolation Forest (anomaly detection for unknown faults)

All models are wrapped in a unified interface with methods:
    - fit(X_train, y_train)
    - predict(X_test)
    - predict_proba(X_test)  # if available
    - evaluate(X_test, y_test)

Usage:
    from models.baseline_detector import RuleBasedDetector, RandomForestDetector, evaluate_model

    # Rule-based (no training needed)
    detector = RuleBasedDetector(loss_threshold=15.0, latency_threshold=20.0)
    y_pred = detector.predict(X_test)

    # ML models
    model = RandomForestDetector(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred, classes)

Dependencies
------------
- scikit-learn (required)
- xgboost (optional, skipped if not installed)

Thresholds
----------
- packet_loss_threshold: 15% — above this is flagged as fault
- latency_threshold: 20ms — above this is flagged as fault
These can be tuned per experiment.
"""

import logging
from typing import Dict, List, Tuple, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    logging.warning("xgboost not installed. Install with: pip install xgboost")

# Default thresholds for rule-based detector
DEFAULT_LOSS_THRESHOLD = 15.0   # % packet loss
DEFAULT_LATENCY_THRESHOLD = 20.0  # ms RTT

log = logging.getLogger(__name__)


# ============================================================================
# Rule-based detector
# ============================================================================

class RuleBasedDetector:
    """
    Rule-based fault detector using simple thresholds.

    Flags a record as fault if:
        - packet_loss_percentage > loss_threshold OR
        - avg_latency_ms > latency_threshold

    No training needed — just set thresholds.
    """

    def __init__(self, loss_threshold: float = DEFAULT_LOSS_THRESHOLD,
                 latency_threshold: float = DEFAULT_LATENCY_THRESHOLD):
        self.loss_threshold = loss_threshold
        self.latency_threshold = latency_threshold
        self.name = "rule_based"

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict fault labels using thresholds.

        Returns:
            0 = normal, 1 = fault (any type)
        """
        loss_col = "packet_loss_percentage"
        latency_col = "avg_latency_ms"

        loss_mask = (X[loss_col] > self.loss_threshold) if loss_col in X.columns else False
        latency_mask = (X[latency_col] > self.latency_threshold) if latency_col in X.columns else False

        return (loss_mask | latency_mask).astype(int).values

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Return probability of fault (0.0 to 1.0).

        Computed as normalized distance from threshold.
        """
        loss_col = "packet_loss_percentage"
        latency_col = "avg_latency_ms"

        # Normalized score (0 = at threshold, 1 = very high)
        scores = np.zeros(len(X))

        if loss_col in X.columns:
            scores += np.clip(X[loss_col].values / self.loss_threshold, 0, 1)

        if latency_col in X.columns:
            scores += np.clip(X[latency_col].values / self.latency_threshold, 0, 1)

        # Clamp to [0, 1] and normalize
        scores = np.clip(scores, 0, 2) / 2

        # Return [P(normal), P(fault)]
        return np.column_stack([1 - scores, scores])


# ============================================================================
# ML Model wrappers
# ============================================================================

class SKLearnClassifier(BaseEstimator, ClassifierMixin):
    """
    Wrapper for any sklearn classifier that adds evaluation methods.
    """

    def __init__(self, model: ClassifierMixin, name: str = "sklearn"):
        self.model = model
        self.name = name
        self.classes_ = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.model = clone(self.model)
        self.model.fit(X.values, y.values)
        self.classes_ = np.array(sorted(y.unique()))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X.values)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X.values)
        # For models without predict_proba, use decision_function
        if hasattr(self.model, "decision_function"):
            scores = self.model.decision_function(X.values)
            # Binary case
            if len(scores.shape) == 1:
                probs = 1 / (1 + np.exp(-scores))
                return np.column_stack([1 - probs, probs])
            # Multi-class case
            return probs
        raise AttributeError(f"Model {self.model} has no predict_proba or decision_function")

    def score(self, X: pd.DataFrame, y: pd.Series) -> float:
        return self.model.score(X.values, y.values)


class LogisticRegressionDetector(SKLearnClassifier):
    def __init__(self, C: float = 1.0, random_state: int = 42, **kwargs):
        model = LogisticRegression(
            C=C, random_state=random_state, max_iter=1000, **kwargs
        )
        super().__init__(model, "logistic_regression")


class RandomForestDetector(SKLearnClassifier):
    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None,
                 random_state: int = 42, **kwargs):
        model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=random_state, **kwargs
        )
        super().__init__(model, "random_forest")


class XGBoostDetector(SKLearnClassifier):
    def __init__(self, n_estimators: int = 100, max_depth: int = 6,
                 learning_rate: float = 0.1, random_state: int = 42, **kwargs):
        if not XGB_AVAILABLE:
            raise ImportError("xgboost not installed. Install with: pip install xgboost")

        model = xgb.XGBClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, random_state=random_state,
            use_label_encoder=False, eval_metric="logloss", **kwargs
        )
        super().__init__(model, "xgboost")


class IsolationForestDetector(BaseEstimator, ClassifierMixin):
    """
    Anomaly detector using Isolation Forest.

    Trained on NORMAL data only. Flags any point as anomaly if it's
    sufficiently different from normal patterns.

    This is useful for detecting UNKNOWN fault types that weren't
    in the training data.
    """

    def __init__(self, contamination: float = 0.1, random_state: int = 42, **kwargs):
        self.contamination = contamination
        self.random_state = random_state
        self.model = IsolationForest(
            contamination=contamination, random_state=random_state, **kwargs
        )
        self.name = "isolation_forest"

    def fit(self, X: pd.DataFrame, y: pd.Series):
        # Fit only on normal data
        normal_mask = (y == 0) if y.dtype == "int" else (y == "normal")
        X_normal = X[normal_mask]
        log.info(f"IsolationForest fitting on {len(X_normal)} normal samples")

        self.model.fit(X_normal.values)
        self.classes_ = np.array([0, 1])  # 0=normal, 1=anomaly
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        # IsolationForest returns -1 for anomaly, 1 for normal
        pred = self.model.predict(X.values)
        # Convert to 0=normal, 1=anomaly
        return (pred == -1).astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        # Use decision_function as anomaly score
        scores = self.model.decision_function(X.values)
        # Invert: more negative = more anomalous
        probs = 1 / (1 + np.exp(scores - scores.mean()))
        return np.column_stack([1 - probs, probs])


# ============================================================================
# Evaluation functions
# ============================================================================

def evaluate_model(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    classes: Optional[List[str]] = None,
    prefix: str = "",
) -> Dict[str, float]:
    """
    Compute standard classification metrics.

    Returns:
        dict with accuracy, precision, recall, F1, and confusion matrix values
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) == 0:
        log.warning("Empty y_true, returning zero metrics")
        return {f"{prefix}accuracy": 0.0, f"{prefix}precision": 0.0,
                f"{prefix}recall": 0.0, f"{prefix}f1": 0.0}

    # Binary classification
    unique_y = np.unique(y_true)
    if len(unique_y) == 2:
        metrics = {
            f"{prefix}accuracy": accuracy_score(y_true, y_pred),
            f"{prefix}precision": precision_score(y_true, y_pred, zero_division=0),
            f"{prefix}recall": recall_score(y_true, y_pred, zero_division=0),
            f"{prefix}f1": f1_score(y_true, y_pred, zero_division=0),
        }
    else:
        # Multi-class
        metrics = {
            f"{prefix}accuracy": accuracy_score(y_true, y_pred),
            f"{prefix}precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
            f"{prefix}recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
            f"{prefix}f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        }

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics[f"{prefix}confusion_matrix"] = cm.tolist()

    if classes is not None and len(classes) > 0:
        # Use labels parameter to ensure consistent class ordering
        # and avoid errors when predicted classes don't match all known classes
        metrics[f"{prefix}class_report"] = classification_report(
            y_true, y_pred, labels=np.unique(np.concatenate([y_true, y_pred])), 
            target_names=[str(c) for c in np.unique(np.concatenate([y_true, y_pred]))], 
            output_dict=True, zero_division=0
        )

    return metrics


def evaluate_all_models(
    models: Dict[str, SKLearnClassifier],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    classes: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Train and evaluate multiple models, returning metrics for each.
    """
    results = {}

    for name, model in models.items():
        log.info(f"Training {name}...")
        model.fit(X_train, y_train)

        y_val_pred = model.predict(X_val)
        metrics = evaluate_model(y_val, y_val_pred, classes, prefix=f"{name}_")

        # Add training metrics
        y_train_pred = model.predict(X_train)
        train_metrics = evaluate_model(y_train, y_train_pred, classes, prefix=f"{name}_train_")

        metrics.update(train_metrics)
        results[name] = metrics

        log.info(
            f"{name}: val acc={metrics[f'{name}_accuracy']:.3f}, "
            f"val f1={metrics.get(f'{name}_f1', metrics.get(f'{name}_f1_macro', 0)):.3f}"
        )

    return results


# ============================================================================
# Threshold tuning for rule-based detector
# ============================================================================

def find_optimal_thresholds(
    X_val: pd.DataFrame,
    y_val: pd.Series,
    loss_range: Tuple[float, float] = (5, 50),
    latency_range: Tuple[float, float] = (5, 50),
    steps: int = 10,
) -> Dict[str, float]:
    """
    Find optimal thresholds for rule-based detector using validation data.

    Returns dict with 'loss_threshold' and 'latency_threshold'.
    """
    from sklearn.metrics import f1_score

    best_f1 = 0
    best_loss = DEFAULT_LOSS_THRESHOLD
    best_latency = DEFAULT_LATENCY_THRESHOLD

    loss_vals = np.linspace(loss_range[0], loss_range[1], steps)
    latency_vals = np.linspace(latency_range[0], latency_range[1], steps)

    for loss in loss_vals:
        for latency in latency_vals:
            detector = RuleBasedDetector(loss_threshold=loss, latency_threshold=latency)
            y_pred = detector.predict(X_val)
            f1 = f1_score(y_val, y_pred, zero_division=0)

            if f1 > best_f1:
                best_f1 = f1
                best_loss = loss
                best_latency = latency

    log.info(f"Optimal thresholds: loss={best_loss:.1f}%, latency={best_latency:.1f}ms (F1={best_f1:.3f})")

    return {"loss_threshold": best_loss, "latency_threshold": best_latency}


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Quick test with synthetic data
    np.random.seed(42)
    n = 100

    X_test = pd.DataFrame({
        "packet_loss_percentage": np.concatenate([
            np.random.uniform(0, 5, 50),  # normal
            np.random.uniform(20, 50, 50),  # fault
        ]),
        "avg_latency_ms": np.concatenate([
            np.random.uniform(0, 5, 50),  # normal
            np.random.uniform(30, 60, 50),  # fault
        ]),
    })

    y_test = np.concatenate([np.zeros(50), np.ones(50)])

    # Rule-based
    detector = RuleBasedDetector(loss_threshold=15.0, latency_threshold=20.0)
    y_pred = detector.predict(X_test)
    print(f"Rule-based: acc={accuracy_score(y_test, y_pred):.2f}")

    # RandomForest
    model = RandomForestDetector(n_estimators=10, max_depth=5, random_state=42)
    model.fit(X_test, y_test)
    y_pred = model.predict(X_test)
    print(f"RandomForest: acc={accuracy_score(y_test, y_pred):.2f}")

    if XGB_AVAILABLE:
        model = XGBoostDetector(n_estimators=10, random_state=42)
        model.fit(X_test, y_test)
        y_pred = model.predict(X_test)
        print(f"XGBoost: acc={accuracy_score(y_test, y_pred):.2f}")

    # IsolationForest (trained on normal only)
    normal_mask = y_test == 0
    X_normal = X_test[normal_mask]
    y_normal = y_test[normal_mask]

    iso = IsolationForestDetector(contamination=0.1, random_state=42)
    iso.fit(X_normal, y_normal)
    y_pred = iso.predict(X_test)
    print(f"IsolationForest: acc={accuracy_score(y_test, y_pred):.2f}")
