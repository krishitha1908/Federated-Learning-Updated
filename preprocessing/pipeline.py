"""
Data preprocessing pipeline for network fault telemetry.

Handles:
- Loading CSV datasets (both legacy and enhanced schema)
- Parsing and normalizing timestamps
- Handling missing values
- Normalizing numerical features
- Encoding categorical fields (domain, role, fault_label)
- Creating time-based or experiment-based train/val/test splits

Usage:
    from preprocessing.pipeline import load_datasets, preprocess_features, train_val_test_split

    # Load multiple datasets
    dfs = load_datasets([
        "telemetry/data/normal_telemetry.csv",
        "telemetry/data/fault_packet_loss_30.csv"
    ])

    # Preprocess for ML (returns X, y)
    X, y = preprocess_features(dfs, target_col="fault_label")

    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
        X, y, test_size=0.2, val_size=0.1, random_state=42
    )

Design decisions
----------------
1.  Use pandas for all data manipulation — convenient for CSV handling
    and column operations.

2.  Separate train/val/test splits by experiment_id to avoid data leakage.
    If an experiment is partially in train and partially in test, the model
    will see the same fault injection sequence in both, which is leakage.

3.  Numerical features are normalized using StandardScaler (z-score).
    This helps gradient-based models converge faster.

4.  Categorical features are one-hot encoded.
    For binary labels like fault/no-fault, we also support label encoding.

5.  Cumulative counters (rx_packets, tx_packets) are NOT used directly
    as features — compute deltas/rates in the features module instead.
"""

import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)

# Expected column sets
ENHANCED_COLUMNS = [
    "timestamp", "experiment_id", "node", "domain", "role", "interface",
    "fault_label", "cpu_load", "memory_available_kb",
    "rx_packets", "tx_packets", "rx_errors", "tx_errors",
    "packet_loss_percentage", "avg_latency_ms", "min_latency_ms", "max_latency_ms",
]

LEGACY_COLUMNS = [
    "timestamp", "node", "interface",
    "cpu_load", "memory_available_kb",
    "rx_packets", "tx_packets", "rx_errors", "tx_errors",
]

# Numerical columns to normalize
NUMERICAL_COLS = [
    "cpu_load", "memory_available_kb",
    "rx_packets", "tx_packets", "rx_errors", "tx_errors",
    "packet_loss_percentage", "avg_latency_ms",
    "min_latency_ms", "max_latency_ms",
]

# Categorical columns to encode
CATEGORICAL_COLS = ["domain", "role", "interface", "fault_label", "node"]

# Target column defaults
DEFAULT_TARGET = "fault_label"


# ============================================================================
# Data Loading
# ============================================================================

def load_csv(path: Path, column_subset: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Load a single CSV file into a pandas DataFrame.

    Parameters
    ----------
    path            : path to CSV file
    column_subset   : optional list of columns to keep; None keeps all

    Returns
    -------
    DataFrame with the loaded data
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    # Use usecols if column_subset is provided to avoid parsing errors
    if column_subset:
        try:
            df = pd.read_csv(path, usecols=column_subset)
        except ValueError as e:
            # Some columns may be missing — try to load only available columns
            log.warning(f"Column subset parse failed for {path}: {e}")
            with open(path) as f:
                header = f.readline().strip().split(",")
            available = [c for c in column_subset if c in header]
            df = pd.read_csv(path, usecols=available)
    else:
        df = pd.read_csv(path)

    log.debug(f"Loaded {len(df)} rows from {path} ({len(df.columns)} columns)")
    return df


def load_datasets(paths: List[Path], column_subset: Optional[List[str]] = None) -> List[pd.DataFrame]:
    """
    Load multiple CSV files.

    Parameters
    ----------
    paths           : list of paths to CSV files
    column_subset   : optional list of columns to keep in each DataFrame

    Returns
    -------
    List of DataFrames, one per input path
    """
    return [load_csv(p, column_subset) for p in paths]


# ============================================================================
# Timestamp Handling
# ============================================================================

def parse_timestamps(df: pd.DataFrame, col: str = "timestamp") -> pd.DataFrame:
    """
    Parse ISO-8601 timestamps to pandas datetime.
    """
    if col not in df.columns:
        raise ValueError(f"Timestamp column '{col}' not found in DataFrame")

    df[col] = pd.to_datetime(df[col], utc=True)
    return df


def sort_by_timestamp(df: pd.DataFrame, col: str = "timestamp") -> pd.DataFrame:
    """
    Sort DataFrame chronologically by timestamp column.
    """
    if col not in df.columns:
        raise ValueError(f"Timestamp column '{col}' not found")

    return df.sort_values(by=col).reset_index(drop=True)


# ============================================================================
# Missing Values
# ============================================================================

def handle_missing_values(
    df: pd.DataFrame,
    numerical_strategy: str = "median",
    categorical_strategy: str = "mode",
) -> pd.DataFrame:
    """
    Handle missing values in the DataFrame.

    Parameters
    ----------
    df                      : input DataFrame
    numerical_strategy      : "mean", "median", or "constant" for numerical cols
    categorical_strategy    : "mode" or "constant" for categorical cols

    Returns
    -------
    DataFrame with no missing values
    """
    df = df.copy()

    # Identify columns by type
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    # Numerical
    if numerical_strategy == "mean":
        for c in num_cols:
            if c in df.columns:
                df[c] = df[c].fillna(df[c].mean())
    elif numerical_strategy == "median":
        for c in num_cols:
            if c in df.columns:
                df[c] = df[c].fillna(df[c].median())
    elif numerical_strategy == "constant":
        for c in num_cols:
            if c in df.columns:
                df[c] = df[c].fillna(0.0)

    # Categorical
    if categorical_strategy == "mode":
        for c in cat_cols:
            if c in df.columns:
                if not df[c].mode().empty:
                    df[c] = df[c].fillna(df[c].mode()[0])
                else:
                    df[c] = df[c].fillna("unknown")
    elif categorical_strategy == "constant":
        for c in cat_cols:
            if c in df.columns:
                df[c] = df[c].fillna("missing")

    log.debug(f"Missing values after handling: {df.isnull().sum().sum()}")
    return df


# ============================================================================
# Normalization
# ============================================================================

def normalize_numerical(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    scaler: Optional[StandardScaler] = None,
    fit: bool = True,
) -> Tuple[pd.DataFrame, Optional[StandardScaler]]:
    """
    Normalize numerical columns using StandardScaler (z-score).

    Parameters
    ----------
    df          : input DataFrame
    columns     : list of columns to normalize; None uses default NUMERICAL_COLS
    scaler      : pre-fitted scaler; if None, a new one is created
    fit         : if True, fit the scaler on this data; if False, use existing

    Returns
    -------
    Normalized DataFrame and the fitted scaler (for later use on test data)
    """
    if columns is None:
        columns = NUMERICAL_COLS.copy()

    # Only use columns that exist in the DataFrame and are numeric
    available = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not available:
        return df, None

    if fit:
        scaler = StandardScaler()
        df[available] = scaler.fit_transform(df[available])
    else:
        if scaler is None:
            raise ValueError("scaler must be provided when fit=False")
        df[available] = scaler.transform(df[available])

    return df, scaler


# ============================================================================
# Encoding
# ============================================================================

def encode_categorical(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    encoders: Optional[Dict[str, LabelEncoder]] = None,
    fit: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Encode categorical columns as integers using LabelEncoder.

    Parameters
    ----------
    df          : input DataFrame
    columns     : list of columns to encode; None uses default CATEGORICAL_COLS
    encoders    : pre-fitted encoders; if None, new ones are created
    fit         : if True, fit encoders on this data; if False, use existing

    Returns
    -------
    Encoded DataFrame and a dict of fitted encoders
    """
    if columns is None:
        columns = CATEGORICAL_COLS.copy()

    if encoders is None:
        encoders = {}

    for col in columns:
        if col not in df.columns:
            continue

        if fit:
            encoders[col] = LabelEncoder()
            df[col] = encoders[col].fit_transform(df[col].astype(str))
        else:
            if col not in encoders:
                log.warning(f"No encoder for column {col}, skipping")
                continue
            # Handle unseen categories gracefully
            try:
                df[col] = encoders[col].transform(df[col].astype(str))
            except ValueError:
                log.warning(f"Unseen categories in {col}, mapping to -1")
                known = set(encoders[col].classes_)
                df[col] = df[col].apply(lambda x: encoders[col].transform([str(x)])[0] if str(x) in known else -1)

    log.debug(f"Encoded columns: {list(encoders.keys())}")
    return df, encoders


# ============================================================================
# Feature Engineering Wrapper
# ============================================================================

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Call the features module to compute time-series features.

    This is a thin wrapper that allows the preprocessing module to depend
    on the features module without importing it at module load time.

    Parameters
    ----------
    df      : input DataFrame

    Returns
    -------
    DataFrame with computed features added
    """
    try:
        from features import engineering as fe
        return fe.compute_features(df)
    except ImportError:
        log.warning("features.engineering not available, skipping feature computation")
        return df


# ============================================================================
# Train/Val/Test Split
# ============================================================================

def train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    stratify: bool = True,
    split_by_experiment: bool = True,
    experiment_col: str = "experiment_id",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Split data into train/val/test sets.

    Parameters
    ----------
    X               : feature DataFrame
    y               : target Series
    test_size       : fraction of data for test set
    val_size        : fraction of data for validation set
    random_state    : random seed
    stratify        : if True, stratify by experiment_id
    split_by_experiment: if True, split entire experiments to avoid leakage;
                        if False, split samples randomly
    experiment_col  : column to use for experiment grouping

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    if split_by_experiment:
        if experiment_col not in X.columns:
            raise ValueError(f"Experiment column '{experiment_col}' not found in X")

        # Get unique experiments
        experiments = X[experiment_col].unique()
        n_exp = len(experiments)
        n_test = max(1, int(n_exp * test_size))
        n_val = max(1, int(n_exp * val_size))

        # Shuffle experiments
        rng = np.random.RandomState(random_state)
        shuffled_exp = experiments.copy()
        rng.shuffle(shuffled_exp)

        # Assign experiments to splits
        test_exp = set(shuffled_exp[:n_test])
        val_exp = set(shuffled_exp[n_test:n_test + n_val])
        train_exp = set(shuffled_exp[n_test + n_val:])

        log.info(
            "Split: train=%d exps (%.1f%%), val=%d exps (%.1f%%), test=%d exps (%.1f%%)",
            len(train_exp), 100 * len(train_exp) / n_exp,
            len(val_exp), 100 * len(val_exp) / n_exp,
            len(test_exp), 100 * len(test_exp) / n_exp,
        )

        # Build masks
        train_mask = X[experiment_col].isin(train_exp)
        val_mask = X[experiment_col].isin(val_exp)
        test_mask = X[experiment_col].isin(test_exp)
    else:
        # Sample-wise splitting (for binary classification)
        log.info("Splitting by sample (not by experiment)")
        test_mask = np.full(len(X), False)
        val_mask = np.full(len(X), False)
        
        # Get indices for random split
        indices = np.arange(len(X))
        rng = np.random.RandomState(random_state)
        rng.shuffle(indices)
        
        n_test = int(len(X) * test_size)
        n_val = int(len(X) * val_size)
        
        test_mask[indices[:n_test]] = True
        val_mask[indices[n_test:n_test + n_val]] = True
        train_mask = ~(test_mask | val_mask)

    X_train = X[train_mask].copy()
    X_val = X[val_mask].copy()
    X_test = X[test_mask].copy()

    y_train = y[train_mask].copy()
    y_val = y[val_mask].copy()
    y_test = y[test_mask].copy()

    log.info(
        "Data split: train=%d samples, val=%d samples, test=%d samples",
        len(X_train), len(X_val), len(X_test),
    )
    
    log.info(f"Train classes: {np.unique(y_train)}")
    log.info(f"Val classes: {np.unique(y_val)}")
    log.info(f"Test classes: {np.unique(y_test)}")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================================================
# Full Pipeline
# ============================================================================

def preprocess_for_ml(
    dfs: List[pd.DataFrame],
    target_col: str = DEFAULT_TARGET,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    include_raw_counters: bool = False,
    return_scaler: bool = False,
    return_encoders: bool = False,
) -> Dict[str, Any]:
    """
    Run the full preprocessing pipeline on multiple datasets.

    Parameters
    ----------
    dfs                     : list of DataFrames to process
    target_col              : column to use as target (default: fault_label)
    test_size, val_size     : split fractions
    random_state            : random seed
    include_raw_counters    : if True, keep rx_packets, tx_packets; if False, drop them
    return_scaler           : return fitted scaler in result dict
    return_encoders         : return fitted encoders in result dict

    Returns
    -------
    Dict with keys:
        X_train, X_val, X_test, y_train, y_val, y_test
        optional: scaler, encoders, feature_columns, target_classes
    """
    # 1. Concatenate datasets
    df = pd.concat(dfs, ignore_index=True)
    log.info(f"Combined dataset: {len(df)} rows, {len(df.columns)} columns")

    # 2. Parse timestamps
    df = parse_timestamps(df)
    df = sort_by_timestamp(df)

    # 3. Handle missing values
    df = handle_missing_values(df)

    # 4. Create binary fault label (1=fault, 0=normal) if fault_label is present
    # This ensures multi-class experiments can contribute to both classes
    if "fault_label" in df.columns:
        df["is_fault"] = (df["fault_label"] != "normal").astype(int)
        log.info(f"Created binary is_fault column. Values: {df['is_fault'].value_counts().to_dict()}")

    # 5. Encode categorical
    df, encoders = encode_categorical(df)

    # 5. Create features (time-series)
    df = create_features(df)

    # 6. Prepare features
    feature_cols = [c for c in df.columns if c not in (target_col, "timestamp", "experiment_id")]
    if not include_raw_counters:
        feature_cols = [c for c in feature_cols if c not in ("rx_packets", "tx_packets")]

    # Keep experiment_id for train/val/test split — it's already in X
    # But we need to convert it to numeric if it's categorical
    if "experiment_id" in feature_cols:
        feature_cols.remove("experiment_id")

    # Convert all object columns to numeric, coerce errors to NaN
    for col in feature_cols:
        if col in df.columns and df[col].dtype == "object":
            df[col] = pd.to_numeric(df[col], errors="coerce")
            log.debug(f"Converted column {col} from object to numeric")

    # Filter out any columns that are still non-numeric
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < len(feature_cols):
        dropped = set(feature_cols) - set(numeric_cols)
        log.warning(f"Dropping non-numeric columns: {dropped}")
        feature_cols = numeric_cols

    # 6b. Add experiment_id back for the split
    X = df[feature_cols].copy()
    if "experiment_id" not in X.columns and "experiment_id" in df.columns:
        X = X.copy()
        X["experiment_id"] = df["experiment_id"].values

    y = df[target_col].copy()

    # 7. Normalize numerical features
    X, scaler = normalize_numerical(X)

    # 8. Split
    # Use sample-wise splitting for binary classification (is_fault)
    # Use experiment-wise splitting for multi-class classification (experiment_id)
    split_by_exp = target_col in ("experiment_id",)
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
        X, y, test_size, val_size, random_state, split_by_experiment=split_by_exp
    )

    # Convert experiment_id to numeric if it's still a string
    if "experiment_id" in X_train.columns:
        exp_dtype = str(X_train["experiment_id"].dtype)
        if exp_dtype in ("object", "str", "string"):
            # Use LabelEncoder for consistent encoding across splits
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            # Fit on all experiment_ids
            all_exp_ids = pd.concat([X_train["experiment_id"], X_val["experiment_id"], X_test["experiment_id"]])
            le.fit(all_exp_ids.astype(str))
            
            X_train["experiment_id"] = le.transform(X_train["experiment_id"].astype(str))
            X_val["experiment_id"] = le.transform(X_val["experiment_id"].astype(str))
            X_test["experiment_id"] = le.transform(X_test["experiment_id"].astype(str))
            log.debug(f"Converted experiment_id from {exp_dtype} to int64")

    # 9. Encode target if categorical
    if y_train.dtype == "object":
        target_encoder = LabelEncoder()
        y_train = pd.Series(target_encoder.fit_transform(y_train), name=target_col)
        y_val = pd.Series(target_encoder.transform(y_val), name=target_col)
        y_test = pd.Series(target_encoder.transform(y_test), name=target_col)
        target_classes = target_encoder.classes_
    else:
        target_classes = y.unique()
        target_encoder = None

    result = {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "feature_columns": feature_cols,
        "target_classes": target_classes,
        "target_col": target_col,
    }

    if return_scaler:
        result["scaler"] = scaler
    if return_encoders:
        result["encoders"] = encoders
    if target_encoder is not None:
        result["target_encoder"] = target_encoder
    # Keep experiment_ids for analysis (splitting uses it internally)
    result["experiment_ids"] = df["experiment_id"].copy() if "experiment_id" in df.columns else None

    log.info(
        "Preprocessing complete. Train: %d, Val: %d, Test: %d samples",
        len(X_train), len(X_val), len(X_test),
    )

    return result


# ============================================================================
# Utility functions
# ============================================================================

def get_class_distribution(y: pd.Series, name: str = "y") -> pd.Series:
    """
    Get class distribution as percentages.
    """
    counts = y.value_counts()
    pct = 100 * counts / len(y)
    return pd.DataFrame({"count": counts, "pct": pct.round(2)})


def check_balance(y_train: pd.Series, y_val: pd.Series, y_test: pd.Series) -> None:
    """
    Log class distribution for each split to check for balance issues.
    """
    for split_name, split_y in [("train", y_train), ("val", y_val), ("test", y_test)]:
        dist = get_class_distribution(split_y, split_name)
        log.info(f"Class distribution ({split_name}):\n{dist}")


# ============================================================================
# CLI / Test
# ============================================================================

if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Quick smoke test with existing data
    from pathlib import Path

    data_dir = Path("telemetry/data")

    dfs = load_datasets([
        data_dir / "normal_telemetry.csv",
        data_dir / "fault_packet_loss_30.csv",
    ])

    result = preprocess_for_ml(dfs, random_state=42)

    print(f"Train samples: {len(result['X_train'])}")
    print(f"Val samples: {len(result['X_val'])}")
    print(f"Test samples: {len(result['X_test'])}")
    print(f"Features: {len(result['feature_columns'])}")
    print(f"Classes: {result['target_classes']}")
