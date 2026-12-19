# Spatio-Temporal Air Quality Forecasting Using a Physics-Informed Triple Fusion Graph Neural Network

A physics-informed Spatio-Temporal Graph Neural Network (STGNN) for hourly PM2.5 forecasting across Delhi's air quality monitoring network. The project investigates whether combining geographic relationships, atmospheric wind transport, and data-driven graph learning can improve forecasting accuracy and reliability under challenging environmental conditions.

## Overview

Conventional data-driven forecasting models primarily learn correlations from historical observations. However, these relationships may become unreliable during sensor outages and extreme pollution events.

This project introduces a **Triple Fusion Spatio-Temporal Graph Neural Network** that integrates three complementary graph representations:

1. **Geographic Distance Graph:** Models spatial relationships between monitoring stations using Haversine distances and a Gaussian kernel.
2. **Physics-Informed Wind Transport Graph:** Represents directional pollutant transport using hourly wind vectors from ECMWF ERA5 reanalysis data.
3. **Latent Learned Graph:** Learns data-driven relationships between stations through a trainable adjacency matrix.

The three graphs are dynamically combined through a learnable fusion mechanism, allowing the model to incorporate physical structure while retaining the flexibility of data-driven learning.

## Research Objectives

- Develop a physics-informed graph architecture for spatio-temporal PM2.5 forecasting.
- Evaluate the contribution of geographic proximity and atmospheric wind transport to spatial modelling.
- Compare physics-based, data-driven, and hybrid graph structures under identical training conditions.
- Investigate model robustness during simulated sensor blackouts and extreme pollution spikes.
- Evaluate safety-critical forecasting errors, particularly instances where dangerous pollution conditions are incorrectly predicted as safe.

## Proposed Architecture

The framework uses a shared GRU-GCN backbone across four model variants, enabling controlled comparisons of different graph topologies.

### Triple Fusion Graph

The proposed architecture combines the three adjacency matrices using a learnable convex combination:

\[
A_{\text{fused}} =
\alpha A_{\text{dist}} +
\beta A_{\text{wind}} +
\gamma A_{\text{learned}}
\]

where the fusion coefficients are non-negative and sum to one.

### Shared Spatio-Temporal Backbone

- **Temporal modelling:** A Gated Recurrent Unit (GRU) processes 24-hour PM2.5 sequences independently for each monitoring station.
- **Spatial modelling:** A Graph Convolutional Network (GCN) propagates learned temporal representations across connected monitoring stations.
- **Prediction:** A fully connected layer generates the next-hour PM2.5 forecast for all stations.

Four graph configurations are evaluated:

| Model | Graph structure |
|---|---|
| Model 1 | Geographic Distance Graph |
| Model 2 | Physics-Informed Wind Graph |
| Model 3 | Latent Learned Graph |
| Model 4 | Proposed Triple Fusion Graph |

## Dataset and Preprocessing

The experiments use hourly air quality observations from **Delhi during 2020**, together with meteorological and geographic information.

| Data source | Purpose |
|---|---|
| Kaggle Indian Air Quality Dataset | Hourly PM2.5 observations and monitoring station information |
| ECMWF ERA5 Reanalysis | Hourly 10-metre eastward and northward wind components |
| OpenStreetMap Nominatim API | Geographic coordinates for monitoring stations |

### Dataset preparation

- Geographic filtering to monitoring stations within Delhi.
- Temporal filtering to the year 2020.
- Removal of stations with more than 20% missing observations.
- Linear interpolation for gaps of up to six consecutive hours.
- Final network of **30 monitoring stations**.
- Construction of a preprocessed tensor of dimensions \(4369 \times 30 \times 1\).
- Z-score normalisation using training-set statistics to prevent future-data leakage.

PM2.5 was retained as the sole node feature to isolate the effect of graph structure on forecasting performance.

## Training and Evaluation

All four architectures were trained under identical experimental conditions.

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Temporal model | GRU |
| Spatial model | GCN |
| Input window | 24 hours |
| Prediction horizon | Next hour |
| Training partition | First 70% of temporal observations |
| Optimiser | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Training epochs | 15 |
| Loss function | Mean Squared Error (MSE) |
| Primary evaluation metric | RMSE (µg/m³) |

### Robustness experiments

In addition to standard forecasting evaluation, the framework was assessed under challenging conditions:

- **Sensor Blackout Test:** Simulates missing sensor measurements and evaluates forecasting robustness as network availability decreases.
- **Pollution Spike Test:** Evaluates performance during periods of exceptionally high PM2.5 concentrations.
- **Fatal Risk Flip Evaluation:** Counts instances where the model predicts safe air quality despite genuinely dangerous pollution conditions.

## Results

### Quantitative comparison

The proposed Triple Fusion architecture achieved the lowest RMSE across all three evaluation conditions.

| Model | Normal RMSE | Blackout RMSE | Spike RMSE | Fatal Risk Flips |
|---|---:|---:|---:|---:|
| Distance | 42.35 | 113.40 | 122.53 | 1,876 |
| Wind | 45.04 | 122.53 | 134.71 | 4,071 |
| Learned | 37.33 | 107.79 | 111.71 | 434 |
| **Triple Fusion** | **22.02** | **90.08** | **64.90** | **32** |

*RMSE values are reported in µg/m³.*

### Key findings

- Achieved a normal test RMSE of **22.02 µg/m³**, approximately 41% lower than the best-performing baseline.
- Reduced blackout-condition RMSE to **90.08 µg/m³**, outperforming the individual graph configurations.
- Achieved a spike-condition RMSE of **64.90 µg/m³**, compared with 111.71 µg/m³ for the learned graph baseline.
- Reduced Fatal Risk Flips from **434 to 32** compared with the learned graph baseline, representing a substantial reduction in dangerous false-safe predictions.

These findings demonstrate the potential value of combining physical information with learned spatial relationships for more robust air quality forecasting.

## Technologies Used

- **Programming Language:** Python
- **Deep Learning:** PyTorch
- **Neural Network Architectures:** GRU, GCN, Spatio-Temporal Graph Neural Networks
- **Data Processing:** Pandas, NumPy
- **Geospatial Processing:** Haversine distance, OpenStreetMap Nominatim
- **Meteorological Data:** ECMWF ERA5 Reanalysis
- **Evaluation:** RMSE, sensor blackout analysis, pollution spike analysis, Fatal Risk Flips

## Repository Contents

The repository contains the implementation and supporting project materials for the graph construction, model development, training, and evaluation pipeline.

**Note:** The original `station_hour.csv` dataset is excluded from this repository because of its size. The dataset must be obtained separately from its original source before running the complete pipeline. ERA5 wind data and other required inputs may also need to be obtained separately.

## Limitations and Future Work

The study has several limitations that provide directions for further research:

- The model uses PM2.5 as its only node feature; incorporating additional pollutants such as NO2, CO, and PM10 could improve environmental representation.
- Geographic and wind adjacency matrices are precomputed and static, limiting their ability to capture seasonal changes in atmospheric conditions.
- Experiments are restricted to Delhi and the year 2020, so generalisation to other cities and time periods remains to be established.
- Further evaluation across multiple geographical regions and more recent datasets would help assess broader applicability.

Future extensions include dynamic graph construction, multivariate environmental inputs, cross-city evaluation, and integration with IoT-based air quality monitoring and early-warning systems.

## Authors

- Yukti Bagaria
- Aayra Charania
- Shree Bhende
- Krish Burla
- Supriya Agrawal

**Institution:** NMIMS Mukesh Patel School of Technology Management and Engineering, Mumbai, India.

---

*This repository accompanies research on physics-informed spatio-temporal graph learning for urban air quality forecasting.*
