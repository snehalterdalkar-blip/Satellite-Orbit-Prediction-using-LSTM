import os
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

DATA_DIR = r"E:\Satellite_LSTM\data\processed"

TRAIN_FILE = os.path.join(
    DATA_DIR,
    "train.csv"
)

VAL_FILE = os.path.join(
    DATA_DIR,
    "val.csv"
)

TEST_FILE = os.path.join(
    DATA_DIR,
    "test.csv"
)


# ============================================================
# OUTPUT FILES
# ============================================================

X_TRAIN_FILE = os.path.join(
    DATA_DIR,
    "X_train.npy"
)

Y_TRAIN_FILE = os.path.join(
    DATA_DIR,
    "y_train.npy"
)

X_VAL_FILE = os.path.join(
    DATA_DIR,
    "X_val.npy"
)

Y_VAL_FILE = os.path.join(
    DATA_DIR,
    "y_val.npy"
)

X_TEST_FILE = os.path.join(
    DATA_DIR,
    "X_test.npy"
)

Y_TEST_FILE = os.path.join(
    DATA_DIR,
    "y_test.npy"
)


# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCE_LENGTH = 96

FEATURES = [
    "X_km",
    "Y_km",
    "Z_km",
    "Vx_km_s",
    "Vy_km_s",
    "Vz_km_s",
    "a_km",
    "e",
    "i_deg",
    "sin_RAAN",
    "cos_RAAN",
    "sin_omega",
    "cos_omega",
    "sin_nu",
    "cos_nu"
]

TARGETS = [
    "delta_X_km",
    "delta_Y_km",
    "delta_Z_km"
]


# ============================================================
# FUNCTION
# ============================================================

def create_sequences(df):

    X = df[FEATURES].values.astype(np.float32)

    y = df[TARGETS].values.astype(np.float32)

    X_sequences = []
    y_targets = []

    # The target at row i corresponds to the movement
    # from time i -> i+15 minutes.
    #
    # Therefore, the 96 previous observations ending at i
    # are used to predict the target at i.

    for i in range(
        SEQUENCE_LENGTH - 1,
        len(df)
    ):

        X_seq = X[
            i - SEQUENCE_LENGTH + 1 :
            i + 1
        ]

        y_target = y[i]

        X_sequences.append(X_seq)
        y_targets.append(y_target)

    return (
        np.array(X_sequences, dtype=np.float32),
        np.array(y_targets, dtype=np.float32)
    )


# ============================================================
# MAIN
# ============================================================

print("=" * 60)
print("STEP 5: 24-HOUR LSTM SEQUENCE CREATION")
print("=" * 60)

print(
    f"\nSequence length: {SEQUENCE_LENGTH} time steps"
)

print(
    "Sampling interval: 15 minutes"
)

print(
    "History represented: 24 hours"
)

print(
    f"Features per time step: {len(FEATURES)}"
)

print(
    f"Target values: {len(TARGETS)}"
)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading datasets...")

train_df = pd.read_csv(
    TRAIN_FILE,
    parse_dates=["timestamp"]
)

val_df = pd.read_csv(
    VAL_FILE,
    parse_dates=["timestamp"]
)

test_df = pd.read_csv(
    TEST_FILE,
    parse_dates=["timestamp"]
)


# ============================================================
# CREATE SEQUENCES
# ============================================================

print("\nCreating training sequences...")

X_train, y_train = create_sequences(
    train_df
)

print("Creating validation sequences...")

X_val, y_val = create_sequences(
    val_df
)

print("Creating test sequences...")

X_test, y_test = create_sequences(
    test_df
)


# ============================================================
# CHECK SHAPES
# ============================================================

print("\n" + "=" * 60)
print("SEQUENCE SHAPES")
print("=" * 60)

print(
    f"\nX_train shape: {X_train.shape}"
)

print(
    f"y_train shape: {y_train.shape}"
)

print(
    f"X_val shape:   {X_val.shape}"
)

print(
    f"y_val shape:   {y_val.shape}"
)

print(
    f"X_test shape:  {X_test.shape}"
)

print(
    f"y_test shape:  {y_test.shape}"
)


# ============================================================
# VERIFY EXPECTED SHAPES
# ============================================================

expected_train_samples = (
    len(train_df) - SEQUENCE_LENGTH + 1
)

expected_val_samples = (
    len(val_df) - SEQUENCE_LENGTH + 1
)

expected_test_samples = (
    len(test_df) - SEQUENCE_LENGTH + 1
)


if X_train.shape != (
    expected_train_samples,
    SEQUENCE_LENGTH,
    len(FEATURES)
):
    raise ValueError(
        "Training sequence shape is incorrect."
    )


if X_val.shape != (
    expected_val_samples,
    SEQUENCE_LENGTH,
    len(FEATURES)
):
    raise ValueError(
        "Validation sequence shape is incorrect."
    )


if X_test.shape != (
    expected_test_samples,
    SEQUENCE_LENGTH,
    len(FEATURES)
):
    raise ValueError(
        "Test sequence shape is incorrect."
    )


if y_train.shape != (
    expected_train_samples,
    len(TARGETS)
):
    raise ValueError(
        "Training target shape is incorrect."
    )


if y_val.shape != (
    expected_val_samples,
    len(TARGETS)
):
    raise ValueError(
        "Validation target shape is incorrect."
    )


if y_test.shape != (
    expected_test_samples,
    len(TARGETS)
):
    raise ValueError(
        "Test target shape is incorrect."
    )


print(
    "\n✓ All sequence shapes verified."
)


# ============================================================
# CHECK FOR NaN / INF
# ============================================================

arrays = {
    "X_train": X_train,
    "y_train": y_train,
    "X_val": X_val,
    "y_val": y_val,
    "X_test": X_test,
    "y_test": y_test
}

for name, array in arrays.items():

    if np.isnan(array).any():
        raise ValueError(
            f"NaN found in {name}."
        )

    if np.isinf(array).any():
        raise ValueError(
            f"Inf found in {name}."
        )


print(
    "✓ No NaN/Inf values found."
)


# ============================================================
# SAVE
# ============================================================

print("\nSaving NumPy arrays...")

np.save(
    X_TRAIN_FILE,
    X_train
)

np.save(
    Y_TRAIN_FILE,
    y_train
)

np.save(
    X_VAL_FILE,
    X_val
)

np.save(
    Y_VAL_FILE,
    y_val
)

np.save(
    X_TEST_FILE,
    X_test
)

np.save(
    Y_TEST_FILE,
    y_test
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("STEP 5 COMPLETE")
print("=" * 60)

print("\nSaved files:")

print(X_TRAIN_FILE)
print(Y_TRAIN_FILE)

print(X_VAL_FILE)
print(Y_VAL_FILE)

print(X_TEST_FILE)
print(Y_TEST_FILE)

print("\nFinal input shape:")
print(
    "(samples, 96 time steps, 15 features)"
)

print("\nFinal target shape:")
print(
    "(samples, 3 targets)"
)

print(
    "\n✓ 24-hour history created."
)

print(
    "✓ Train/validation/test remain completely separate."
)

print(
    "✓ No random shuffling was performed."
)