import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
import joblib


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"E:\Satellite_LSTM"

DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

MODEL_FILE = os.path.join(
    BASE_DIR,
    "models",
    "g18_lstm.keras"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results"
)

PLOTS_DIR = os.path.join(
    RESULTS_DIR,
    "plots"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

os.makedirs(
    PLOTS_DIR,
    exist_ok=True
)


# ============================================================
# FILE PATHS
# ============================================================

X_TEST_FILE = os.path.join(
    DATA_DIR,
    "X_test.npy"
)

Y_TEST_FILE = os.path.join(
    DATA_DIR,
    "y_test.npy"
)

TEST_CSV_FILE = os.path.join(
    DATA_DIR,
    "test.csv"
)

TARGET_SCALER_FILE = os.path.join(
    DATA_DIR,
    "target_scaler.pkl"
)


# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCE_LENGTH = 96

N_FEATURES = 15

N_TARGETS = 3


# ============================================================
# START
# ============================================================

print("=" * 70)
print("STEP 7: FINAL TEST EVALUATION")
print("=" * 70)


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\nLoading test data...")

X_test = np.load(
    X_TEST_FILE
)

y_test_scaled = np.load(
    Y_TEST_FILE
)

print(
    f"X_test shape: {X_test.shape}"
)

print(
    f"y_test shape: {y_test_scaled.shape}"
)


# ============================================================
# VERIFY TEST DATA
# ============================================================

if X_test.shape[1:] != (
    SEQUENCE_LENGTH,
    N_FEATURES
):
    raise ValueError(
        "X_test shape is incorrect."
    )


if y_test_scaled.shape[1] != N_TARGETS:
    raise ValueError(
        "y_test shape is incorrect."
    )


if np.isnan(X_test).any():
    raise ValueError(
        "NaN found in X_test."
    )


if np.isnan(y_test_scaled).any():
    raise ValueError(
        "NaN found in y_test."
    )


if np.isinf(X_test).any():
    raise ValueError(
        "Inf found in X_test."
    )


if np.isinf(y_test_scaled).any():
    raise ValueError(
        "Inf found in y_test."
    )


print(
    "✓ Test data verified."
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading trained model...")

model = load_model(
    MODEL_FILE
)

print(
    "✓ Model loaded successfully."
)


# ============================================================
# LOAD TARGET SCALER
# ============================================================

print("\nLoading target scaler...")

target_scaler = joblib.load(
    TARGET_SCALER_FILE
)

print(
    "✓ Target scaler loaded."
)


# ============================================================
# LOAD TEST CSV
# ============================================================

print("\nLoading test dataframe...")

test_df = pd.read_csv(
    TEST_CSV_FILE,
    parse_dates=["timestamp"]
)

print(
    f"Test dataframe shape: {test_df.shape}"
)


# ============================================================
# VERIFY TEST DATAFRAME
# ============================================================

required_columns = [
    "timestamp",
    "X_km",
    "Y_km",
    "Z_km"
]


for column in required_columns:

    if column not in test_df.columns:

        raise ValueError(
            f"Required column missing: {column}"
        )


# ============================================================
# GENERATE TEST PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)

y_pred_scaled = model.predict(
    X_test,
    batch_size=64,
    verbose=1
)

print(
    f"\nPredicted scaled shape: {y_pred_scaled.shape}"
)


# ============================================================
# INVERSE TRANSFORM
# ============================================================

print("\nConverting predictions back to km...")

y_pred_delta = target_scaler.inverse_transform(
    y_pred_scaled
)

y_test_delta = target_scaler.inverse_transform(
    y_test_scaled
)

print(
    "✓ Delta values converted back to physical units."
)


# ============================================================
# TEST SEQUENCE ALIGNMENT
# ============================================================

# Each sequence contains 96 samples.
#
# Sequence 1:
#     rows 0 to 95
#
# Its target is the position delta associated with
# the final sample in that sequence.
#
# Sequence 2:
#     rows 1 to 96
#
# Its target corresponds to row 96.
#
# Therefore, for 5271 test records and sequence length 96:
#
#     Number of sequences
#     = 5271 - 96 + 1
#     = 5176
#
# The current position for the first prediction is row 95.
#
# The current position for the last prediction is row 5270.

start_index = SEQUENCE_LENGTH - 1

end_index = (
    start_index + len(y_test_delta)
)


if end_index > len(test_df):

    raise ValueError(
        "Test dataframe is too short for sequence alignment."
    )


print("\n" + "=" * 70)
print("TEST SEQUENCE ALIGNMENT")
print("=" * 70)

print(
    f"\nTest dataframe records : {len(test_df)}"
)

print(
    f"Sequence length        : {SEQUENCE_LENGTH}"
)

print(
    f"Number of predictions  : {len(y_test_delta)}"
)

print(
    f"First target row       : {start_index}"
)

print(
    f"Last target row        : {end_index - 1}"
)

print(
    "\n✓ Test sequence alignment verified."
)


# ============================================================
# CURRENT POSITION
# ============================================================

# Position at the end of each input sequence.

current_position = test_df.iloc[
    start_index:end_index
][
    [
        "X_km",
        "Y_km",
        "Z_km"
    ]
].values


# ============================================================
# ACTUAL NEXT POSITION
# ============================================================

# Target definition:
#
# ΔX = X(t+1) - X(t)
# ΔY = Y(t+1) - Y(t)
# ΔZ = Z(t+1) - Z(t)
#
# Therefore:
#
# X(t+1) = X(t) + ΔX
# Y(t+1) = Y(t) + ΔY
# Z(t+1) = Z(t) + ΔZ

actual_position = (
    current_position
    +
    y_test_delta
)


# ============================================================
# PREDICTED NEXT POSITION
# ============================================================

predicted_position = (
    current_position
    +
    y_pred_delta
)


# ============================================================
# PERSISTENCE BASELINE
# ============================================================

# Simple baseline:
#
# Predict that the satellite remains at
# its current position.

baseline_position = (
    current_position.copy()
)


# ============================================================
# CALCULATE ERRORS
# ============================================================

error = (
    predicted_position
    -
    actual_position
)

baseline_error = (
    baseline_position
    -
    actual_position
)


# ============================================================
# AXIS-WISE METRICS
# ============================================================

axis_names = [
    "X",
    "Y",
    "Z"
]

metrics = []


for i, axis in enumerate(axis_names):

    # LSTM RMSE
    rmse = np.sqrt(
        np.mean(
            error[:, i] ** 2
        )
    )

    # LSTM MAE
    mae = np.mean(
        np.abs(
            error[:, i]
        )
    )

    # Persistence RMSE
    baseline_rmse = np.sqrt(
        np.mean(
            baseline_error[:, i] ** 2
        )
    )

    # Persistence MAE
    baseline_mae = np.mean(
        np.abs(
            baseline_error[:, i]
        )
    )

    metrics.append(
        {
            "axis": axis,
            "LSTM_RMSE_km": rmse,
            "LSTM_MAE_km": mae,
            "Persistence_RMSE_km": baseline_rmse,
            "Persistence_MAE_km": baseline_mae
        }
    )


# ============================================================
# 3D POSITION ERROR
# ============================================================

position_error_3d = np.sqrt(
    error[:, 0] ** 2
    +
    error[:, 1] ** 2
    +
    error[:, 2] ** 2
)


baseline_error_3d = np.sqrt(
    baseline_error[:, 0] ** 2
    +
    baseline_error[:, 1] ** 2
    +
    baseline_error[:, 2] ** 2
)


# ============================================================
# 3D METRICS
# ============================================================

three_d_rmse = np.sqrt(
    np.mean(
        position_error_3d ** 2
    )
)

three_d_mae = np.mean(
    position_error_3d
)

three_d_mean = np.mean(
    position_error_3d
)

three_d_median = np.median(
    position_error_3d
)

three_d_max = np.max(
    position_error_3d
)


# ============================================================
# NORMALIZED 3D POSITION ERROR
# ============================================================

# Approximate GPS orbital radius
REFERENCE_ORBITAL_RADIUS_KM = 26500.0

# Normalized 3D RMSE as percentage of orbital radius
normalized_3d_error_percent = (
    (three_d_rmse / REFERENCE_ORBITAL_RADIUS_KM) * 100
)

print(
    f"\nNormalized 3D Position Error: "
    f"{normalized_3d_error_percent:.3f}%"
)


# ============================================================
# BASELINE 3D METRICS
# ============================================================

baseline_3d_rmse = np.sqrt(
    np.mean(
        baseline_error_3d ** 2
    )
)

baseline_3d_mean = np.mean(
    baseline_error_3d
)


# ============================================================
# PRINT AXIS-WISE RESULTS
# ============================================================

print("\n" + "=" * 70)
print("AXIS-WISE RESULTS")
print("=" * 70)


for metric in metrics:

    print(
        f"\n{metric['axis']} axis:"
    )

    print(
        f"  LSTM RMSE       : "
        f"{metric['LSTM_RMSE_km']:.6f} km"
    )

    print(
        f"  LSTM MAE        : "
        f"{metric['LSTM_MAE_km']:.6f} km"
    )

    print(
        f"  Persistence RMSE: "
        f"{metric['Persistence_RMSE_km']:.6f} km"
    )

    print(
        f"  Persistence MAE : "
        f"{metric['Persistence_MAE_km']:.6f} km"
    )


# ============================================================
# PRINT 3D RESULTS
# ============================================================

print("\n" + "=" * 70)
print("3D POSITION ERROR")
print("=" * 70)


print(
    f"\nLSTM 3D RMSE      : "
    f"{three_d_rmse:.6f} km"
)

print(
    f"LSTM 3D MAE       : "
    f"{three_d_mae:.6f} km"
)

print(
    f"LSTM Mean Error    : "
    f"{three_d_mean:.6f} km"
)

print(
    f"LSTM Median Error  : "
    f"{three_d_median:.6f} km"
)

print(
    f"LSTM Maximum Error : "
    f"{three_d_max:.6f} km"
)


print(
    f"\nBaseline 3D RMSE  : "
    f"{baseline_3d_rmse:.6f} km"
)

print(
    f"Baseline Mean Error: "
    f"{baseline_3d_mean:.6f} km"
)


# ============================================================
# IMPROVEMENT OVER BASELINE
# ============================================================

if baseline_3d_rmse > 0:

    improvement = (
        (
            baseline_3d_rmse
            -
            three_d_rmse
        )
        /
        baseline_3d_rmse
        *
        100
    )

else:

    improvement = 0.0


print("\n" + "=" * 70)
print("BASELINE COMPARISON")
print("=" * 70)


print(
    f"\n3D RMSE improvement over persistence: "
    f"{improvement:.2f}%"
)


# ============================================================
# SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame(
    metrics
)


three_d_row = pd.DataFrame(
    [
        {
            "axis": "3D",
            "LSTM_RMSE_km": three_d_rmse,
            "LSTM_MAE_km": three_d_mae,
            "Persistence_RMSE_km": baseline_3d_rmse,
            "Persistence_MAE_km": baseline_3d_mean,
            "Normalized_3D_Error_percent": normalized_3d_error_percent
        }
    ]
)


metrics_df = pd.concat(
    [
        metrics_df,
        three_d_row
    ],
    ignore_index=True
)


METRICS_FILE = os.path.join(
    RESULTS_DIR,
    "metrics.csv"
)


metrics_df.to_csv(
    METRICS_FILE,
    index=False
)


print(
    f"\n✓ Metrics saved to:"
)

print(
    METRICS_FILE
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_timestamps = (
    test_df[
        "timestamp"
    ].iloc[
        start_index:end_index
    ].reset_index(
        drop=True
    )
)


predictions_df = pd.DataFrame(
    {
        "timestamp":
            prediction_timestamps,

        "actual_X_km":
            actual_position[:, 0],

        "predicted_X_km":
            predicted_position[:, 0],

        "actual_Y_km":
            actual_position[:, 1],

        "predicted_Y_km":
            predicted_position[:, 1],

        "actual_Z_km":
            actual_position[:, 2],

        "predicted_Z_km":
            predicted_position[:, 2],

        "position_error_3D_km":
            position_error_3d,

        "baseline_error_3D_km":
            baseline_error_3d
    }
)


PREDICTIONS_FILE = os.path.join(
    RESULTS_DIR,
    "predictions.csv"
)


predictions_df.to_csv(
    PREDICTIONS_FILE,
    index=False
)


print(
    "\n✓ Predictions saved to:"
)

print(
    PREDICTIONS_FILE
)


# ============================================================
# PLOT 1 — X POSITION
# ============================================================

# Show first 7 days of test predictions
PLOT_POINTS = min(
    7 * 96,
    len(prediction_timestamps)
)

plot_time = prediction_timestamps.iloc[:PLOT_POINTS]

plt.figure(figsize=(14, 6))

plt.plot(
    plot_time,
    actual_position[:PLOT_POINTS, 0],
    label="Actual X",
    linewidth=1.5
)

plt.plot(
    plot_time,
    predicted_position[:PLOT_POINTS, 0],
    label="Predicted X",
    linewidth=1.5
)

plt.xlabel("Time")
plt.ylabel("X Position (km)")
plt.title("G18 Satellite — Actual vs Predicted X Position (First 7 Days)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        PLOTS_DIR,
        "actual_vs_predicted_X.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# PLOT 2 — Y POSITION
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    plot_time,
    actual_position[:PLOT_POINTS, 1],
    label="Actual Y",
    linewidth=1.5
)

plt.plot(
    plot_time,
    predicted_position[:PLOT_POINTS, 1],
    label="Predicted Y",
    linewidth=1.5
)

plt.xlabel("Time")
plt.ylabel("Y Position (km)")
plt.title("G18 Satellite — Actual vs Predicted Y Position (First 7 Days)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        PLOTS_DIR,
        "actual_vs_predicted_Y.png"
    ),
    dpi=300
)

plt.close()
# ============================================================
# PLOT 3 — Z POSITION
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    plot_time,
    actual_position[:PLOT_POINTS, 2],
    label="Actual Z",
    linewidth=1.5
)

plt.plot(
    plot_time,
    predicted_position[:PLOT_POINTS, 2],
    label="Predicted Z",
    linewidth=1.5
)

plt.xlabel("Time")
plt.ylabel("Z Position (km)")
plt.title("G18 Satellite — Actual vs Predicted Z Position (First 7 Days)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        PLOTS_DIR,
        "actual_vs_predicted_Z.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# PLOT 4 — 3D POSITION ERROR
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    prediction_timestamps,
    position_error_3d,
    linewidth=1.2,
    label="3D Position Error"
)

plt.axhline(
    three_d_rmse,
    linestyle="--",
    linewidth=2,
    label=f"3D RMSE = {three_d_rmse:.2f} km"
)

plt.axhline(
    three_d_mean,
    linestyle=":",
    linewidth=2,
    label=f"Mean Error = {three_d_mean:.2f} km"
)

plt.xlabel("Time")
plt.ylabel("3D Position Error (km)")
plt.title("G18 Satellite — 15-Minute-Ahead 3D Position Prediction Error")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        PLOTS_DIR,
        "3D_position_error.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# PLOT 5 — 3D TRAJECTORY
# ============================================================

fig = plt.figure(figsize=(10, 8))

ax = fig.add_subplot(
    111,
    projection="3d"
)

ax.plot(
    actual_position[:, 0],
    actual_position[:, 1],
    actual_position[:, 2],
    label="Actual trajectory",
    linewidth=1.2
)

ax.plot(
    predicted_position[:, 0],
    predicted_position[:, 1],
    predicted_position[:, 2],
    label="Predicted trajectory",
    linewidth=1.2
)

ax.set_xlabel("X Position (km)")
ax.set_ylabel("Y Position (km)")
ax.set_zlabel("Z Position (km)")

ax.set_title(
    "G18 Satellite — Actual vs Predicted 3D Trajectory"
)

ax.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        PLOTS_DIR,
        "3D_trajectory.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# PLOT 6 — 3D ERROR DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 6))

plt.hist(
    position_error_3d,
    bins=50
)

plt.axvline(
    three_d_rmse,
    linestyle="--",
    linewidth=2,
    label=f"3D RMSE = {three_d_rmse:.2f} km"
)

plt.xlabel("3D Position Error (km)")
plt.ylabel("Number of Predictions")

plt.title(
    "G18 Satellite — Distribution of 3D Position Prediction Error"
)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        PLOTS_DIR,
        "3D_error_distribution.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("STEP 7 COMPLETE")
print("=" * 70)


print(
    "\n✓ Test set evaluated."
)

print(
    "✓ Predictions converted back to km."
)

print(
    "✓ 3D position error calculated."
)

print(
    "✓ Persistence baseline calculated."
)

print(
    "✓ Metrics saved."
)

print(
    "✓ Predictions saved."
)

print(
    "✓ Five evaluation plots generated."
)


print(
    "\nResults folder:"
)

print(
    RESULTS_DIR
)