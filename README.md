# P07 · Long Short-Term Memory (Hochreiter & Schmidhuber, 1997)

**CS-320 Artificial Neural Networks & Deep Learning · Semester Project · Group 7 · BS-AI 2024F · NUST Balochistan Campus · Fall 2026**

We study the LSTM paper in two ways:
1. **Reproduce its main claim:** a plain RNN cannot learn long time lags, while an LSTM can, because its cell state (the *constant error carousel*) lets the error flow back without vanishing.
2. **Apply it to real data:** forecast the air temperature **24 hours ahead** from the last 5 days of 14 weather measurements (Jena Climate, 2009–2016), and compare LSTMs with a plain RNN and simple baselines.

## Team

| Member | Reg. no. | Part |
|---|---|---|
| Syed Ali Asghar (team lead) | 508491 | LSTM cell from scratch, check against `nn.LSTM`, the paper's adding-problem experiment, vanishing-gradient analysis |
| Waniya Khan | 527292 | Data pipeline, EDA, time split, baselines (persistence, ridge regression) |
| Duaa Amna Durrani | 514986 | LSTM / stacked LSTM / RNN forecasting, training with early stopping, test evaluation |

## Notebooks

Each notebook runs on its own on free Google Colab. Use **Runtime → Change runtime type → T4 GPU**, then **Run all**. The last cell of each notebook prints its findings.

| Notebook | Owner | What it does | Open |
|---|---|---|---|
| `P07_1_data_baselines_Waniya.ipynb` | Waniya | Loads Jena Climate, fixes sensor errors, builds wind-vector and time features, chronological 70/15/15 split, EDA, persistence and ridge baselines | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/P07-LSTM/blob/main/notebooks/P07_1_data_baselines_Waniya.ipynb) |
| `P07_2_lstm_from_scratch_Ali.ipynb` | Ali | LSTM cell written from the paper's equations (with and without forget gate), numerical check against `nn.LSTM`, adding problem at T = 50 and 100 (RNN vs 1997 LSTM vs LSTM + forget gate), gradient-flow plot | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/P07-LSTM/blob/main/notebooks/P07_2_lstm_from_scratch_Ali.ipynb) |
| `P07_3_lstm_forecasting_Duaa.ipynb` | Duaa | Simple RNN vs LSTM vs stacked LSTM on the weather data, early stopping on validation, test MAE in °C vs persistence, forecast and error plots | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/P07-LSTM/blob/main/notebooks/P07_3_lstm_forecasting_Duaa.ipynb) |

## Results

| Experiment | Result |
|---|---|
| Our LSTM cell vs `nn.LSTM` | [max difference, from notebook 2] |
| Adding problem, T = 50 / 100 (test MSE; guessing = 0.167) | [RNN / LSTM 1997 / LSTM + forget gate, from notebook 2] |
| Temperature 24 h ahead, test MAE (°C) | [persistence / ridge / RNN / LSTM / stacked LSTM, from notebooks 1 and 3] |

## Data

Jena Climate dataset (Max Planck Institute for Biogeochemistry, 2009–2016), downloaded inside the notebooks from the TensorFlow datasets bucket. It is not stored in this repository.

## References

- S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation* 9(8), 1735–1780, 1997.
- F. A. Gers, J. Schmidhuber and F. Cummins, "Learning to Forget: Continual Prediction with LSTM," *Neural Computation* 12(10), 2000.

## AI-use disclosure

Generative AI (Claude) helped draft code and explanations. Every member ran the notebooks, checked the results and can explain each line of their own part.
