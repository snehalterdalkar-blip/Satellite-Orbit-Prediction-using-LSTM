import os
import gzip
import glob
import pandas as pd
from datetime import datetime, timedelta


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))

INPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "sp3_2024"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "G18_2024.csv"
)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# PARSE ONE SP3 FILE
# ============================================================

def parse_sp3_file(filepath):

    records = []

    current_epoch = None

    with gzip.open(
        filepath,
        "rt",
        errors="replace"
    ) as file:

        for line in file:

            # ------------------------------------------------
            # Epoch line
            # ------------------------------------------------
            #
            # Example:
            #
            # *  2024  1  1  0  0  0.00000000
            #

            if line.startswith("*"):

                parts = line.split()

                year = int(parts[1])
                month = int(parts[2])
                day = int(parts[3])
                hour = int(parts[4])
                minute = int(parts[5])
                second = float(parts[6])

                current_epoch = datetime(
                    year,
                    month,
                    day,
                    hour,
                    minute,
                    int(second)
                )

            # ------------------------------------------------
            # Position record
            # ------------------------------------------------
            #
            # P + satellite number
            #
            # Example:
            #
            # PG18 X Y Z CLOCK
            #

            elif line.startswith("PG18"):

                if current_epoch is None:
                    continue

                parts = line.split()

                x = float(parts[1])
                y = float(parts[2])
                z = float(parts[3])
                clock = float(parts[4])

                records.append(
                    {
                        "timestamp": current_epoch,
                        "X_km": x,
                        "Y_km": y,
                        "Z_km": z,
                        "clock": clock
                    }
                )

    return records


# ============================================================
# FIND ALL SP3 FILES
# ============================================================

sp3_files = sorted(
    glob.glob(
        os.path.join(
            INPUT_DIR,
            "*.SP3.gz"
        )
    )
)


print("=" * 60)
print("SP3 FILE PARSER")
print("=" * 60)

print(
    f"SP3 files found: {len(sp3_files)}"
)


# ============================================================
# PARSE ALL FILES
# ============================================================

all_records = []

for i, filepath in enumerate(sp3_files, 1):

    filename = os.path.basename(filepath)

    print(
        f"[{i}/{len(sp3_files)}] "
        f"Reading {filename}"
    )

    records = parse_sp3_file(filepath)

    all_records.extend(records)


# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(all_records)


# ============================================================
# CLEAN DATA
# ============================================================

if df.empty:

    raise ValueError(
        "No G18 data was found."
    )


# Sort by timestamp

df = df.sort_values(
    "timestamp"
).reset_index(drop=True)


# Remove duplicate timestamps

df = df.drop_duplicates(
    subset="timestamp"
).reset_index(drop=True)


# ============================================================
# CALCULATE VELOCITY
# ============================================================

# Sampling interval = 15 minutes = 900 seconds

dt = 900.0


df["Vx_km_s"] = (
    df["X_km"].diff() / dt
)

df["Vy_km_s"] = (
    df["Y_km"].diff() / dt
)

df["Vz_km_s"] = (
    df["Z_km"].diff() / dt
)


# ============================================================
# CHECK SAMPLING INTERVAL
# ============================================================

time_difference = (
    df["timestamp"]
    .diff()
    .dt.total_seconds()
)


print("\nSampling interval statistics:")

print(
    time_difference.describe()
)


# ============================================================
# CHECK MISSING INTERVALS
# ============================================================

expected_interval = 900

missing_intervals = (
    time_difference[
        time_difference != expected_interval
    ]
)


print(
    "\nNon-15-minute intervals:",
    len(missing_intervals)
)


# ============================================================
# REMOVE FIRST ROW
# ============================================================

# First row has no velocity because
# there is no previous position.

df = df.dropna().reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# FINAL INFORMATION
# ============================================================

print("\n" + "=" * 60)
print("PARSING COMPLETE")
print("=" * 60)

print(
    f"Total records : {len(df)}"
)

print(
    f"Start time    : {df['timestamp'].min()}"
)

print(
    f"End time      : {df['timestamp'].max()}"
)

print(
    f"Output file   : {OUTPUT_FILE}"
)

print("\nColumns:")

print(
    df.columns.tolist()
)

print("\nFirst 5 rows:")

print(
    df.head()
)