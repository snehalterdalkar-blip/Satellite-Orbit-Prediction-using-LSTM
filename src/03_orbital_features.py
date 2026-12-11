import os
import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================

INPUT_FILE = r"E:\Satellite_LSTM\data\processed\G18_2024.csv"

OUTPUT_FILE = r"E:\Satellite_LSTM\data\processed\G18_orbital_features.csv"


# ============================================================
# CONSTANTS
# ============================================================

MU = 398600.4418          # Earth gravitational parameter [km^3/s^2]
OMEGA_EARTH = 7.2921151467e-5   # Earth rotation rate [rad/s]


# ============================================================
# ECEF -> ECI
# ============================================================

def gmst_angle(jd):
    """
    Greenwich Mean Sidereal Time angle [rad]
    """

    T = (jd - 2451545.0) / 36525.0

    gmst_deg = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * T**2
        - T**3 / 38710000.0
    )

    gmst_deg = gmst_deg % 360.0

    return np.deg2rad(gmst_deg)


def ecef_to_eci(r_ecef, v_ecef, theta):

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    R = np.array([
        [ cos_t, -sin_t, 0],
        [ sin_t,  cos_t, 0],
        [     0,      0, 1]
    ])

    # Earth rotation vector [km/s]
    omega = np.array([0.0, 0.0, OMEGA_EARTH])

    # ECI position
    r_eci = R @ r_ecef

    # ECI velocity
    v_corrected = v_ecef + np.cross(omega, r_ecef)

    v_eci = R @ v_corrected

    return r_eci, v_eci


# ============================================================
# ORBITAL ELEMENTS
# ============================================================

def orbital_elements(r, v):

    r_mag = np.linalg.norm(r)
    v_mag = np.linalg.norm(v)

    # Specific angular momentum
    h = np.cross(r, v)
    h_mag = np.linalg.norm(h)

    # Inclination
    inclination = np.arccos(
        np.clip(h[2] / h_mag, -1.0, 1.0)
    )

    # Node vector
    k = np.array([0.0, 0.0, 1.0])
    n = np.cross(k, h)
    n_mag = np.linalg.norm(n)

    # Eccentricity vector
    e_vec = (
        np.cross(v, h) / MU
        - r / r_mag
    )

    e = np.linalg.norm(e_vec)

    # Specific orbital energy
    energy = v_mag**2 / 2.0 - MU / r_mag

    # Semi-major axis
    a = -MU / (2.0 * energy)

    # RAAN
    if n_mag < 1e-12:
        RAAN = 0.0
    else:
        RAAN = np.arctan2(n[1], n[0])
        RAAN = RAAN % (2.0 * np.pi)

    # Argument of perigee
    if n_mag < 1e-12 or e < 1e-12:
        omega = 0.0
    else:
        omega = np.arctan2(
            np.dot(np.cross(n, e_vec), h) /
            (n_mag * e * h_mag),
            np.dot(n, e_vec) / (n_mag * e)
        )
        omega = omega % (2.0 * np.pi)

    # True anomaly
    if e < 1e-12:
        nu = 0.0
    else:
        nu = np.arctan2(
            np.dot(np.cross(e_vec, r), h) /
            (e * r_mag * h_mag),
            np.dot(e_vec, r) /
            (e * r_mag)
        )
        nu = nu % (2.0 * np.pi)

    return (
        a,
        e,
        np.rad2deg(inclination),
        np.rad2deg(RAAN),
        np.rad2deg(omega),
        np.rad2deg(nu)
    )


# ============================================================
# MAIN
# ============================================================

print("=" * 60)
print("ORBITAL FEATURE CALCULATION")
print("=" * 60)

df = pd.read_csv(INPUT_FILE, parse_dates=["timestamp"])

print(f"Input records: {len(df)}")

# ------------------------------------------------------------
# Sort and remove duplicates
# ------------------------------------------------------------

df = (
    df.sort_values("timestamp")
      .drop_duplicates("timestamp")
      .reset_index(drop=True)
)

# ------------------------------------------------------------
# Time interval
# ------------------------------------------------------------

dt = df["timestamp"].diff().dt.total_seconds()

print("\nTime interval statistics:")
print(dt.describe())

# ------------------------------------------------------------
# Convert position to numpy
# IMPORTANT:
# SP3 positions are already in KM.
# ------------------------------------------------------------

x = df["X_km"].values.astype(float)
y = df["Y_km"].values.astype(float)
z = df["Z_km"].values.astype(float)

# ------------------------------------------------------------
# Calculate ECEF velocity
# km / seconds = km/s
# ------------------------------------------------------------

time_seconds = (
    df["timestamp"] - df["timestamp"].iloc[0]
).dt.total_seconds().values

vx = np.gradient(x, time_seconds)
vy = np.gradient(y, time_seconds)
vz = np.gradient(z, time_seconds)

df["Vx_km_s"] = vx
df["Vy_km_s"] = vy
df["Vz_km_s"] = vz

# ------------------------------------------------------------
# Julian Date
# ------------------------------------------------------------

timestamp = df["timestamp"]

jd = (
    timestamp.astype("int64") / 1e9 / 86400.0
    + 2440587.5
)

# ------------------------------------------------------------
# ECEF -> ECI
# ------------------------------------------------------------

print("\nConverting ECEF -> ECI...")

eci_positions = []
eci_velocities = []

for i in range(len(df)):

    r_ecef = np.array([
        x[i],
        y[i],
        z[i]
    ])

    v_ecef = np.array([
        vx[i],
        vy[i],
        vz[i]
    ])

    theta = gmst_angle(jd[i])

    r_eci, v_eci = ecef_to_eci(
        r_ecef,
        v_ecef,
        theta
    )

    eci_positions.append(r_eci)
    eci_velocities.append(v_eci)


eci_positions = np.array(eci_positions)
eci_velocities = np.array(eci_velocities)

df["X_eci_km"] = eci_positions[:, 0]
df["Y_eci_km"] = eci_positions[:, 1]
df["Z_eci_km"] = eci_positions[:, 2]

df["Vx_eci_km_s"] = eci_velocities[:, 0]
df["Vy_eci_km_s"] = eci_velocities[:, 1]
df["Vz_eci_km_s"] = eci_velocities[:, 2]

# ------------------------------------------------------------
# Calculate orbital elements
# ------------------------------------------------------------

elements = []

for i in range(len(df)):

    r = eci_positions[i]
    v = eci_velocities[i]

    elements.append(
        orbital_elements(r, v)
    )

elements = np.array(elements)

df["a_km"] = elements[:, 0]
df["e"] = elements[:, 1]
df["i_deg"] = elements[:, 2]
df["RAAN_deg"] = elements[:, 3]
df["omega_deg"] = elements[:, 4]
df["nu_deg"] = elements[:, 5]

# ------------------------------------------------------------
# Cyclic encoding
# ------------------------------------------------------------

df["sin_RAAN"] = np.sin(
    np.deg2rad(df["RAAN_deg"])
)

df["cos_RAAN"] = np.cos(
    np.deg2rad(df["RAAN_deg"])
)

df["sin_omega"] = np.sin(
    np.deg2rad(df["omega_deg"])
)

df["cos_omega"] = np.cos(
    np.deg2rad(df["omega_deg"])
)

df["sin_nu"] = np.sin(
    np.deg2rad(df["nu_deg"])
)

df["cos_nu"] = np.cos(
    np.deg2rad(df["nu_deg"])
)

# ------------------------------------------------------------
# Remove invalid values
# ------------------------------------------------------------

before = len(df)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna().reset_index(drop=True)

print(f"\nRemoved invalid rows: {before - len(df)}")

# ------------------------------------------------------------
# Velocity sanity check
# ------------------------------------------------------------

velocity_magnitude = np.sqrt(
    df["Vx_eci_km_s"]**2 +
    df["Vy_eci_km_s"]**2 +
    df["Vz_eci_km_s"]**2
)

df["velocity_km_s"] = velocity_magnitude

# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 60)
print("ORBITAL FEATURES COMPLETE")
print("=" * 60)

print(f"Output records: {len(df)}")

print("\nOutput file:")
print(OUTPUT_FILE)

print("\nOrbital feature statistics:")

print(
    df[
        [
            "a_km",
            "e",
            "i_deg",
            "RAAN_deg",
            "omega_deg",
            "nu_deg"
        ]
    ].describe()
)

print("\nVelocity magnitude statistics:")

print(df["velocity_km_s"].describe())

print("\nFirst 5 orbital rows:")

print(
    df[
        [
            "timestamp",
            "X_eci_km",
            "Y_eci_km",
            "Z_eci_km",
            "a_km",
            "e",
            "i_deg",
            "RAAN_deg",
            "omega_deg",
            "nu_deg"
        ]
    ].head()
)