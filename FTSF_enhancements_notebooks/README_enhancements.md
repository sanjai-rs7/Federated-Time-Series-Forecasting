# Enhancements: Federated Time-Series Forecasting

This pack adds **novel models**, **federated training improvements**, and **explainable AI** tooling.

- Novelty: **FedSpectralPatchMixer (SPM)** + **SpectralMix** augmentation + **drift-aware FedCosine** aggregation.
- Baselines: LSTM / TCN; Moderns: Compact Transformer, Tiny N-BEATS.
- XAI: Integrated Gradients, SmoothGrad, simple LRP (ε-rule).

## Notebooks
- 00_data_and_metrics.ipynb
- 01_baselines_lstm_tcn.ipynb
- 02_transformer_nbeats_patchtst.ipynb
- 03_federated_algorithms.ipynb
- 04_novelty_FedSpectralPatchMixer.ipynb
- 05_personalization_and_hpo.ipynb
- 06_xai_attributions.ipynb
- 07_visualization_dashboard.ipynb
