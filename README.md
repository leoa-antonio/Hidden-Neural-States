# Hidden Neural States

## Project Overview

Neural activity is often high-dimensional, noisy, and difficult to interpret directly. Modern neuroscience experiments can simultaneously record from hundreds or thousands of neurons, producing large matrices of neural activity over time. However, much of this activity is believed to arise from a much lower-dimensional hidden neural state that evolves according to underlying dynamical principles.

This project explores that idea computationally.

Beginning from a simple latent dynamical system, the project simulates high-dimensional neural population activity and investigates whether the original hidden dynamics can be recovered using classical dimensionality reduction techniques such as Principal Component Analysis (PCA) and Singular Value Decomposition (SVD). It concludes by connecting these ideas to state-space models used in modern computational neuroscience.

---

## Mathematical Model

The hidden latent state evolves according to a linear dynamical system

$$
x_{t+1}=Ax_t+w_t
$$

where

- $x_t$ is the hidden latent state
- $A$ governs the dynamics
- $w_t$ is process noise

A population of neurons observes this hidden state through a noisy linear projection

$$
y_t=Cx_t+\varepsilon_t
$$

where

- $C$ is the observation matrix
- $y_t$ is the observed neural activity
- $\varepsilon_t$ is observation noise

The central question is:

> Can the hidden low-dimensional dynamics be recovered from noisy high-dimensional neural recordings?

---

# Repository Structure

```
Hidden-Neural-States/
│
├── notebooks/
│   ├── 01_latent_dynamics.ipynb
│   ├── 02_neural_population_simulation.ipynb
│   ├── 03_pca_and_svd_recovery.ipynb
│   ├── 04_noise_and_dimensionality.ipynb
│   └── 05_state_space_extension.ipynb
│
├── src/
│   ├── dynamics.py
│   ├── simulation.py
│   ├── dimensionality_reduction.py
│   ├── visualization.py
│   └── metrics.py
│
├── figures/
├── reports/
├── data/
├── requirements.txt
├── environment.yml
└── README.md
```

---

# Notebook Overview

## 01 — Hidden Latent Dynamics

Introduces linear dynamical systems and simulates several two-dimensional hidden trajectories, including

- Stable systems
- Rotational dynamics
- Damped oscillations

Key concepts:

- Linear dynamical systems
- Eigenvalues
- Stability
- Phase portraits

---

## 02 — Neural Population Simulation

Projects the latent trajectory into a higher-dimensional neural population using a linear observation model.

Key concepts:

- Observation matrices
- Neural population activity
- Signal plus noise models
- High-dimensional representations

---

## 03 — PCA and SVD Recovery

Applies PCA and SVD to recover the latent structure from simulated neural recordings.

Topics include

- Principal Component Analysis
- Singular Value Decomposition
- Variance explained
- Neural manifold recovery
- Reconstruction error

---

## 04 — Noise and Dimensionality

Investigates how recovery performance changes as observation noise increases.

Recovery quality is evaluated using

- Reconstruction error
- Subspace similarity
- Latent-state correlation

---

## 05 — State-Space Extension

Connects the simulation framework to state-space models used throughout computational neuroscience.

Topics include

- Hidden state estimation
- Process vs. observation noise
- Motivation for Kalman filtering
- Latent dynamical systems

---

# Source Code

The `src` directory contains reusable implementations of the mathematical components used throughout the notebooks.

### `dynamics.py`

Simulation of latent dynamical systems.

### `simulation.py`

Generation of neural population activity from hidden states.

### `dimensionality_reduction.py`

Implementations of PCA, SVD, reconstruction, and variance analysis.

### `visualization.py`

Reusable plotting functions for trajectories, neural activity, and dimensionality reduction.

### `metrics.py`

Evaluation metrics including

- Reconstruction error
- Subspace similarity
- Latent-state correlation

---

# Main Results

This project demonstrates that

- High-dimensional neural activity can arise from simple low-dimensional latent dynamics.
- PCA and SVD successfully recover much of the latent structure when observation noise is low.
- Recovery quality deteriorates as observation noise increases.
- State-space models provide a principled framework for modeling hidden neural dynamics beyond static dimensionality reduction.

---

# Technologies

- Python
- NumPy
- SciPy
- scikit-learn
- Matplotlib
- Jupyter Notebook

---

# Learning Objectives

This project was created as a computational neuroscience learning project to develop an understanding of

- Linear dynamical systems
- Neural population coding
- Matrix decompositions
- Dimensionality reduction
- Statistical learning
- State-space models

Rather than implementing the most sophisticated algorithms possible, the focus is on building intuition for how mathematical models can reveal hidden structure in neural data.

---

# Future Extensions

Planned extensions include

- Nonlinear latent dynamics
- Kalman filtering
- Factor Analysis
- Applications to publicly available neural datasets