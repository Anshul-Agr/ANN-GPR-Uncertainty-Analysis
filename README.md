# ANN–GPR Uncertainty Analysis for MRR Prediction

## Overview
This repository presents a **proof-of-concept research workflow** for predicting **Material Removal Rate (MRR)** using:

- **Artificial Neural Networks (ANN)**
- **Gaussian Process Regression (GPR)**

with a strong focus on **uncertainty propagation, robustness, and model comparison** rather than only point-wise accuracy.

The goal of this repository is to demonstrate familiarity with:
- surrogate modeling,
- Monte Carlo uncertainty analysis,
- deterministic vs probabilistic ML models,
- and statistical evaluation under noisy inputs.

---

## Models Implemented

### Artificial Neural Network (ANN)
- Feedforward regression network
- Levenberg–Marquardt backpropagation
- Data preprocessing using normalization
- Train / validation / test split

### Gaussian Process Regression (GPR)
- ARD squared-exponential kernel
- Standardized inputs
- Predictive mean and variance explicitly modeled

Both models are trained on the **same dataset** for fair comparison.

---

## Analysis Pipeline

1. **Model Training & Validation**
   - Mean Squared Error (MSE)
   - Regression correlation (R)

2. **Error Distribution Analysis**
   - Percentage error probability density
   - ANN vs GPR comparison

3. **Monte Carlo Uncertainty Propagation**
   - Input uncertainty levels: ±1%, ±3%, ±5%
   - Heteroscedastic Gaussian perturbations
   - Output probability density estimation

4. **Statistical Robustness Metrics**
   - Mean and standard deviation
   - Coefficient of Variation (CV)
   - Robustness index (mean / std)
   - Skewness and kurtosis

5. **Risk-Aware Evaluation**
   - Expected loss under uncertainty
   - Failure probability analysis
   - Effect size (Cohen’s d)
   - Friedman and Nemenyi statistical tests

---

## Key Visual Results

### Percentage Error Distribution
- ANN exhibits sharper, more concentrated error distributions
- GPR shows broader error PDFs, reflecting uncertainty awareness

### Monte Carlo Output Distributions
- Output MRR distributions widen as input uncertainty increases
- GPR consistently reflects higher epistemic uncertainty than ANN

### Expected Loss under Input Uncertainty
- ANN shows lower nominal expected loss
- GPR incorporates predictive variance, resulting in higher but more conservative loss estimates

### Relative Variability
- Coefficient of variation increases with uncertainty for both models
- GPR demonstrates higher relative variability, consistent with probabilistic modeling

---



