# Adaptive Conformal Prediction for Chaotic Time Series (Lorenz-63)

This repository contains the code for a simulation study on **uncertainty quantification
under distribution shift** in chaotic dynamical systems, using the Lorenz-63 system as a
testbed.  
The project was developed as a final project for **STAT 538 (Statistical Learning & Modeling)**
and is written with **research-level reproducibility** in mind.

---

## 🔍 Motivation

Chaotic dynamical systems pose a fundamental challenge for uncertainty quantification:
small prediction errors grow rapidly over time, leading to severe **distribution shift**
between training and deployment.

While **split conformal prediction** provides finite-sample, distribution-free coverage
guarantees under exchangeability, these guarantees can break down in **closed-loop,
multi-step forecasting**, where model errors accumulate.

This project studies:
- How conformal prediction behaves under **open-loop vs closed-loop** forecasting
- How **adaptive conformal methods** (rolling window, EWMA) can recover coverage
- How conformal methods compare with a **classical Extended Kalman Filter (EKF)** baseline

---

## 🧠 Methods Overview

### 1. Dynamical system: Lorenz-63
- Nonlinear chaotic system with parameters  
  \( \sigma = 10, \rho = 28, \beta = 8/3 \)
- Numerical integration via **RK4**
- Multiple trajectories initialized **on the attractor**
- Additive Gaussian measurement noise

### 2. Forecasting model
- **LSTM forecaster**
- One-step-ahead training with teacher forcing
- Multi-step rollout evaluated via:
  - **Open-loop** (true observations as inputs)
  - **Closed-loop** (model predictions fed back recursively)

### 3. Conformal prediction
- **Split conformal prediction**
  - Nonconformity score: Euclidean norm of residuals
  - Axis-aligned box intervals
- **Adaptive conformal prediction**
  - Rolling window calibration
  - EWMA-weighted quantile updates
- Calibration residuals computed from open-loop or early-horizon predictions

### 4. Baseline comparison
- **Extended Kalman Filter (EKF)**
  - Nonlinear state transition (Lorenz dynamics)
  - Linearization via Jacobian
  - Gaussian predictive intervals

---

## 📊 Key Findings (Summary)

- **Coverage degradation** is severe for split conformal prediction under closed-loop
  forecasting as the horizon increases.
- **Adaptive conformal methods** successfully track the evolving error distribution
  and restore coverage close to the nominal level.
- EKF intervals rely heavily on Gaussian and linearization assumptions, while conformal
  methods remain **distribution-free**.

Representative figures used in the report can be placed in a lightweight
`figures_demo/` directory (not included by default to keep the repository clean).

---

## 🔁 Reproducibility

All experiments are fully reproducible from code.

### 1. Environment
- Python ≥ 3.9
- Core dependencies: `numpy`, `scipy`, `torch`, `matplotlib`

### 2. Run full experiment pipeline
```bash
python master_experiment.py
