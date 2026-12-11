import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)
from tensorflow.keras.optimizers import Adam


# ============================================================
# PATHS
# ============================================================

DATA_DIR = r"E:\Satellite_LSTM\data\processed"

MODEL_DIR = r"E:\Satellite_LSTM\models"

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "g18_lstm.keras"
)


# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCE_LENGTH = 96

N_FEATURES = 15

N_TARGETS = 3

BATCH_SIZE = 64

EPOCHS = 100

LEARNING_RATE = 0.001


# ============================================================
# REPRODUCIBILITY
# ============================================================

np.random.seed(42)

tf.random.set_seed(42)


# ============================================================
# MAIN
# ============================================================

print("=" * 60)
print("STEP 6: LSTM TRAINING")
print("=" * 60)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading training data...")

X_train = np.load(
    os.path.join(
        DATA_DIR,
        "X_train.npy"
    )
)

y_train = np.load(
    os.path.join(
        DATA_DIR,
        "y_train.npy"
    )

)

print("Loading validation data...")

X_val = np.load(
    os.path.join(
        DATA_DIR,
        "X_val.npy"
    )
)

y_val = np.load(
    os.path.join(
        DATA_DIR,
        "y_val.npy"
    )
)


# ============================================================
# VERIFY DATA SHAPES
# ============================================================

print("\n" + "=" * 60)
print("DATA SHAPES")
print("=" * 60)

print(
    f"\nX_train: {X_train.shape}"
)

print(
    f"y_train: {y_train.shape}"
)

print(
    f"X_val:   {X_val.shape}"
)

print(
    f"y_val:   {y_val.shape}"
)


if X_train.shape[1:] != (
    SEQUENCE_LENGTH,
    N_FEATURES
):
    raise ValueError(
        "X_train shape is incorrect."
    )


if X_val.shape[1:] != (
    SEQUENCE_LENGTH,
    N_FEATURES
):
    raise ValueError(
        "X_val shape is incorrect."
    )


if y_train.shape[1] != N_TARGETS:
    raise ValueError(
        "y_train target dimension is incorrect."
    )


if y_val.shape[1] != N_TARGETS:
    raise ValueError(
        "y_val target dimension is incorrect."
    )


print(
    "\n✓ Input and target shapes verified."
)


# ============================================================
# CHECK NaN / INF
# ============================================================

if np.isnan(X_train).any():
    raise ValueError(
        "NaN found in X_train."
    )

if np.isnan(y_train).any():
    raise ValueError(
        "NaN found in y_train."
    )

if np.isnan(X_val).any():
    raise ValueError(
        "NaN found in X_val."
    )

if np.isnan(y_val).any():
    raise ValueError(
        "NaN found in y_val."
    )


if np.isinf(X_train).any():
    raise ValueError(
        "Inf found in X_train."
    )

if np.isinf(y_train).any():
    raise ValueError(
        "Inf found in y_train."
    )

if np.isinf(X_val).any():
    raise ValueError(
        "Inf found in X_val."
    )

if np.isinf(y_val).any():
    raise ValueError(
        "Inf found in y_val."
    )


print(
    "✓ No NaN/Inf values found."
)


# ============================================================
# BUILD MODEL
# ============================================================

print("\n" + "=" * 60)
print("BUILDING LSTM MODEL")
print("=" * 60)


model = Sequential(
    [
        LSTM(
            128,
            return_sequences=True,
            input_shape=(
                SEQUENCE_LENGTH,
                N_FEATURES
            )
        ),

        Dropout(0.2),

        LSTM(64),

        Dropout(0.2),

        Dense(32, activation="relu"),

        Dense(N_TARGETS)
    ]
)


# ============================================================
# COMPILE
# ============================================================

optimizer = Adam(
    learning_rate=LEARNING_RATE
)

model.compile(
    optimizer=optimizer,
    loss="mse",
    metrics=["mae"]
)


# ============================================================
# MODEL SUMMARY
# ============================================================

print("\nModel architecture:")

model.summary()


# ============================================================
# CREATE MODEL DIRECTORY
# ============================================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# CALLBACKS
# ============================================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
    verbose=1
)

model_checkpoint = ModelCheckpoint(
    MODEL_FILE,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 60)
print("STARTING TRAINING")
print("=" * 60)

print(
    f"\nEpochs: {EPOCHS}"
)

print(
    f"Batch size: {BATCH_SIZE}"
)

print(
    f"Learning rate: {LEARNING_RATE}"
)

print(
    "\nTraining..."
)


history = model.fit(
    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    callbacks=[
        early_stopping,
        model_checkpoint
    ],

    shuffle=False,

    verbose=1
)


# ============================================================
# BEST VALIDATION LOSS
# ============================================================

best_epoch = (
    np.argmin(
        history.history["val_loss"]
    ) + 1
)

best_val_loss = min(
    history.history["val_loss"]
)

best_val_mae = (
    history.history["val_mae"][
        best_epoch - 1
    ]
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("LSTM TRAINING COMPLETE")
print("=" * 60)

print(
    f"\nBest epoch: {best_epoch}"
)

print(
    f"Best validation loss: {best_val_loss:.8f}"
)

print(
    f"Validation MAE at best epoch: {best_val_mae:.8f}"
)

print(
    "\nBest model saved to:"
)

print(MODEL_FILE)

print(
    "\n✓ Early stopping used."
)

print(
    "✓ Best validation model saved."
)

print(
    "✓ Training data was not shuffled."
)

print(
    "✓ Test data was NOT used during training."
)