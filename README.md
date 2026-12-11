# Autonavigation Parameter Generation Using Deep Learning for MEO Satellites

### Satellite Orbit Prediction Using LSTM Neural Networks

## Project Overview

This project focuses on generating autonavigation parameters for a Medium Earth Orbit (MEO) satellite using deep learning techniques.

The system uses historical GPS satellite orbit data to predict future satellite positions. An LSTM (Long Short-Term Memory) neural network is developed to learn temporal patterns in orbital motion and predict the position displacement of GPS satellite G18 (SVN-75).

The objective is to explore data-driven satellite orbit prediction as an alternative approach to conventional physics-based orbital prediction techniques.

## Problem Statement

Satellite navigation systems such as GPS depend on accurate satellite position information for reliable positioning, navigation and timing services.

Predicting future satellite positions is essential for navigation and tracking. This project investigates the use of deep learning models to predict satellite orbital movement using historical orbital observations.

## Project Objectives

- Develop a data-driven satellite orbit prediction pipeline.
- Process precise GPS satellite orbit data from IGS SP3 files.
- Extract meaningful orbital parameters and temporal features.
- Train an LSTM model using 24 hours of historical orbital data.
- Predict future satellite position displacement.
- Evaluate model performance against a persistence baseline.

## Dataset

| Parameter | Details |
|---|---|
| Data Source | IGS Final Precise Orbit (SP3) |
| Satellite | GPS G18 / SVN-75 |
| Orbit Type | Medium Earth Orbit (MEO) |
| Data Period | January–December 2024 |
| Total Records | 35,135 |
| Sampling Interval | 15 minutes |
| Input Features | 15 |

The dataset contains precise satellite position information obtained from IGS Final SP3 orbit files.

## Methodology

The project follows an eight-stage workflow:

### 1. Data Collection
- Downloaded IGS Final SP3 orbit files for 2024.
- Collected precise satellite orbital observations.

### 2. Data Preprocessing
- Parsed SP3 files.
- Extracted GPS G18 satellite records.
- Sorted observations chronologically.
- Verified the 15-minute sampling interval.

### 3. Feature Engineering
Extracted 15 input features:

**Cartesian State Parameters**
- X, Y, Z position
- Vx, Vy, Vz velocity

**Orbital Parameters**
- Semi-major axis (a)
- Eccentricity (e)
- Inclination (i)

**Angular Features**
- sin(RAAN), cos(RAAN)
- sin(Argument of Perigee), cos(Argument of Perigee)
- sin(True Anomaly), cos(True Anomaly)

Orbital elements are calculated after converting coordinates from ECEF to ECI.

### 4. Data Splitting
The dataset was divided chronologically:

- Training: 70% (24,593 records)
- Validation: 15% (5,270 records)
- Testing: 15% (5,271 records)

Feature scalers were fitted using training data only to prevent data leakage.

### 5. Sequence Generation
- Used the previous 96 observations as input.
- Each observation represents a 15-minute interval.
- Total historical input window: 24 hours.
- Input shape: 96 × 15.

### 6. LSTM Model Architecture

The deep learning model consists of:

- Input layer: 96 × 15
- LSTM layer: 128 units
- Dropout: 0.2
- LSTM layer: 64 units
- Dense layer: 32 units
- Output layer: 3 units (ΔX, ΔY, ΔZ)

**Training Configuration**
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Mean Squared Error (MSE)
- Batch size: 64
- Maximum epochs: 100
- Early stopping: Enabled

### 7. Position Prediction
The model predicts changes in the satellite's Cartesian coordinates.

Predicted positions are reconstructed using:

X_pred = X_t + ΔX_pred

Y_pred = Y_t + ΔY_pred

Z_pred = Z_t + ΔZ_pred

### 8. Model Evaluation
The predictions are evaluated using:
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- 3D Position Error
- Persistence Baseline Comparison

## Results and Performance

The trained LSTM model demonstrated significantly better performance than the persistence baseline.

| Evaluation Metric | Result |
|---|---:|
| LSTM 3D RMSE | 125.20 km |
| Persistence 3D RMSE | 2,704.57 km |
| Improvement over baseline | 95.37% |
| Normalized 3D Position Error | 0.47% |

**Key Findings**

- Achieved a 3D position RMSE of 125.20 km.
- Achieved approximately 0.47% normalized position error relative to the GPS satellite's orbital radius.
- Improved 3D RMSE by 95.37% compared with the persistence baseline.
- Predicted orbital trajectories closely followed actual satellite movement in the evaluated test period.

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Joblib

## Repository Structure

```text
Satellite-Orbit-Prediction-using-LSTM/
│
├── src/
│   ├── Data downloading scripts
│   ├── SP3 preprocessing scripts
│   ├── Feature engineering scripts
│   ├── Data splitting and normalization
│   ├── Sequence generation
│   ├── LSTM model training
│   └── Model evaluation
│
├── models/
│   └── g18_lstm.keras
│
├── results/
│   ├── metrics.csv
│   ├── predictions.csv
│   └── plots/
│
├── processed/
│
├── requirements.txt
└── README.md
```

## Future Scope

- Explore Physics-Informed Neural Networks (PINNs).
- Improve long-term satellite orbit prediction.
- Incorporate additional orbital perturbations.
- Experiment with advanced deep learning architectures.
- Investigate onboard navigation parameter generation.

## Project Team

**Department of Electronics and Communication Engineering**

Maulana Azad National Institute of Technology (MANIT), Bhopal


- Snehal Terdalkar
- Akanksha Jaiswal
- Jahanvi Patnaik
- Prachi Rahi

**Project Supervisor:** Dr. Suryakant Gautam

---

*Developed as a final-year engineering project exploring deep learning applications in satellite navigation and orbit prediction.*
