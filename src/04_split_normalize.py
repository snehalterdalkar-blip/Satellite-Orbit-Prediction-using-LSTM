import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = r"E:\Satellite_LSTM\data\processed\G18_orbital_features.csv"

OUTPUT_DIR = r"E:\Satellite_LSTM\data\processed"

TRAIN_FILE = os.path.join(OUTPUT_DIR, "train.csv")
VAL_FILE = os.path.join(OUTPUT_DIR, "val.csv")
TEST_FILE = os.path.join(OUTPUT_DIR, "test.csv")

FEATURE_SCALER_FILE = os.path.join(
    OUTPUT_DIR, "feature_scaler.pkl"
)

TARGET_SCALER_FILE = os.path.join(
    OUTPUT_DIR, "target_scaler.pkl"
)


# ============================================================
# FEATURES
# ============================================================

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


# ============================================================
# TARGETS
# ============================================================

TARGETS = [
    "delta_X_km",
    "delta_Y_km",
    "delta_Z_km"
]


# ============================================================
# MAIN
# ============================================================

print("=" * 60)
print("STEP 4: CHRONOLOGICAL SPLIT + NORMALIZATION")
print("=" * 60)


# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["timestamp"]
)

df = (
    df.sort_values("timestamp")
      .drop_duplicates("timestamp")
      .reset_index(drop=True)
)

print(f"\nTotal records: {len(df)}")
print(f"Start: {df['timestamp'].iloc[0]}")
print(f"End:   {df['timestamp'].iloc[-1]}")


# ============================================================
# CREATE 15-MINUTE POSITION DELTA TARGET
# ============================================================

df["delta_X_km"] = (
    df["X_km"].shift(-1) - df["X_km"]
)

df["delta_Y_km"] = (
    df["Y_km"].shift(-1) - df["Y_km"]
)

df["delta_Z_km"] = (
    df["Z_km"].shift(-1) - df["Z_km"]
)

# Last row has no future target
df = df.iloc[:-1].copy()


# ============================================================
# CHECK FEATURES AND TARGETS
# ============================================================

missing_features = [
    f for f in FEATURES
    if f not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing feature columns: {missing_features}"
    )

missing_targets = [
    t for t in TARGETS
    if t not in df.columns
]

if missing_targets:
    raise ValueError(
        f"Missing target columns: {missing_targets}"
    )


# ============================================================
# CHECK FOR INVALID VALUES
# ============================================================

required_columns = FEATURES + TARGETS

if df[required_columns].isnull().any().any():
    raise ValueError(
        "NaN values found in features or targets."
    )

if np.isinf(
    df[required_columns].values
).any():
    raise ValueError(
        "Infinite values found in features or targets."
    )

print(
    "\n✓ Feature and target data contain no NaN/Inf values."
)


# ============================================================
# CHRONOLOGICAL 70 / 15 / 15 SPLIT
# ============================================================

n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_df = df.iloc[:train_end].copy()

val_df = df.iloc[
    train_end:val_end
].copy()

test_df = df.iloc[
    val_end:
].copy()


print("\n" + "=" * 60)
print("CHRONOLOGICAL SPLIT")
print("=" * 60)

print(
    f"\nTRAIN      : {len(train_df)} records"
)

print(
    f"VALIDATION : {len(val_df)} records"
)

print(
    f"TEST       : {len(test_df)} records"
)

print("\nTrain period:")

print(
    train_df["timestamp"].iloc[0],
    "->",
    train_df["timestamp"].iloc[-1]
)

print("\nValidation period:")

print(
    val_df["timestamp"].iloc[0],
    "->",
    val_df["timestamp"].iloc[-1]
)

print("\nTest period:")

print(
    test_df["timestamp"].iloc[0],
    "->",
    test_df["timestamp"].iloc[-1]
)


# ============================================================
# VERIFY CHRONOLOGICAL ORDER
# ============================================================

if not (
    train_df["timestamp"].max()
    < val_df["timestamp"].min()
    and
    val_df["timestamp"].max()
    < test_df["timestamp"].min()
):
    raise ValueError(
        "Chronological split verification FAILED."
    )

print(
    "\n✓ Chronological split verified."
)


# ============================================================
# EXTRACT FEATURES AND TARGETS
# ============================================================

X_train = train_df[
    FEATURES
].values

X_val = val_df[
    FEATURES
].values

X_test = test_df[
    FEATURES
].values

y_train = train_df[
    TARGETS
].values

y_val = val_df[
    TARGETS
].values

y_test = test_df[
    TARGETS
].values


# ============================================================
# FIT SCALERS ONLY ON TRAINING DATA
# ============================================================

feature_scaler = StandardScaler()

target_scaler = StandardScaler()


# IMPORTANT:
# Scalers are fitted ONLY using training data.

feature_scaler.fit(X_train)

target_scaler.fit(y_train)

print(
    "\n✓ Feature scaler fitted ONLY on training data."
)

print(
    "✓ Target scaler fitted ONLY on training data."
)


# ============================================================
# TRANSFORM TRAIN / VALIDATION / TEST
# ============================================================

X_train_scaled = (
    feature_scaler.transform(X_train)
)

X_val_scaled = (
    feature_scaler.transform(X_val)
)

X_test_scaled = (
    feature_scaler.transform(X_test)
)

y_train_scaled = (
    target_scaler.transform(y_train)
)

y_val_scaled = (
    target_scaler.transform(y_val)
)

y_test_scaled = (
    target_scaler.transform(y_test)
)


# ============================================================
# CREATE SCALED DATAFRAMES
# ============================================================

train_scaled = train_df[
    ["timestamp"]
].copy()

val_scaled = val_df[
    ["timestamp"]
].copy()

test_scaled = test_df[
    ["timestamp"]
].copy()


# ============================================================
# ADD SCALED FEATURES
# ============================================================

for i, feature in enumerate(FEATURES):

    train_scaled[feature] = (
        X_train_scaled[:, i]
    )

    val_scaled[feature] = (
        X_val_scaled[:, i]
    )

    test_scaled[feature] = (
        X_test_scaled[:, i]
    )


# ============================================================
# ADD SCALED TARGETS
# ============================================================

for i, target in enumerate(TARGETS):

    train_scaled[target] = (
        y_train_scaled[:, i]
    )

    val_scaled[target] = (
        y_val_scaled[:, i]
    )

    test_scaled[target] = (
        y_test_scaled[:, i]
    )


# ============================================================
# SAVE OUTPUTS
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

train_scaled.to_csv(
    TRAIN_FILE,
    index=False
)

val_scaled.to_csv(
    VAL_FILE,
    index=False
)

test_scaled.to_csv(
    TEST_FILE,
    index=False
)

joblib.dump(
    feature_scaler,
    FEATURE_SCALER_FILE
)

joblib.dump(
    target_scaler,
    TARGET_SCALER_FILE
)


# ============================================================
# SANITY CHECK
# ============================================================

print("\n" + "=" * 60)
print("NORMALIZATION CHECK")
print("=" * 60)

print("\nTraining feature means:")

print(
    np.round(
        X_train_scaled.mean(axis=0),
        4
    )
)

print(
    "\nTraining feature standard deviations:"
)

print(
    np.round(
        X_train_scaled.std(axis=0),
        4
    )
)

print("\nTraining target means:")

print(
    np.round(
        y_train_scaled.mean(axis=0),
        4
    )
)

print(
    "\nTraining target standard deviations:"
)

print(
    np.round(
        y_train_scaled.std(axis=0),
        4
    )
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("STEP 4 COMPLETE")
print("=" * 60)

print("\nFiles created:")

print(TRAIN_FILE)
print(VAL_FILE)
print(TEST_FILE)
print(FEATURE_SCALER_FILE)
print(TARGET_SCALER_FILE)

print(
    "\nFeature count:",
    len(FEATURES)
)

print(
    "Target count:",
    len(TARGETS)
)

print("\nFeatures used:")

for i, feature in enumerate(
    FEATURES,
    1
):
    print(
        f"{i:2d}. {feature}"
    )

print("\nTargets:")

for target in TARGETS:
    print(
        f"- {target}"
    )

print(
    "\n✓ Scaling fitted ONLY on training data."
)

print(
    "✓ Validation and test were NOT used for fitting."
)

print(
    "✓ Chronological split verified."
)