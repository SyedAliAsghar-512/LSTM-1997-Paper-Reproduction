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

**1. Our LSTM is correct.** The hand-written LSTM cell matches PyTorch's `nn.LSTM` to a maximum difference of **7.5 × 10⁻⁸**.

**2. The paper's main claim, reproduced (adding problem).** Test MSE; guessing the mean gives 0.167, "solved" = MSE < 0.01. Same hidden size (32), optimiser and training steps for every model.

| Model | T = 50 steps | T = 100 steps |
|---|---|---|
| Vanilla RNN | 0.1040 ✗ | 0.1683 ✗ |
| LSTM 1997 (no forget gate) | 0.0020 ✓ | 0.1688 ✗ |
| LSTM + forget gate | **0.0014 ✓** | **0.0008 ✓** |

**Why (gradient reaching the first input, relative to the last):** vanilla RNN **2.2 × 10⁻¹⁰** (vanished), LSTM 1997 8.9 × 10⁻⁵, LSTM + forget gate **0.29** (still alive). The plain RNN cannot learn long time lags, while the LSTM's constant error carousel carries the error back, as Hochreiter & Schmidhuber (1997) claimed. In our runs the original 1997 LSTM also failed at T = 100, which is consistent with why the forget gate was added later (Gers et al., 2000).

**3. Real data: temperature 24 hours ahead (Jena Climate, test period Oct 2015 → Dec 2016).**

| Model | Test MAE (°C) | vs persistence |
|---|---|---|
| Persistence ("same as now") | 2.51 | – |
| Mean of last 24 h | 3.37 | worse |
| Ridge regression (last 24 h, all features) | 2.27 | 9.5% better |
| Simple RNN (64) | **2.21** | **12.1% better** |
| LSTM (64) | 2.26 | 9.7% better |
| Stacked LSTM (2 × 64, dropout 0.2) | 2.24 | 10.6% better |

All networks beat persistence, but here the **simple RNN is slightly better than the LSTMs**, and ridge regression is close. A 24-hour temperature forecast depends mostly on the last day and the daily/yearly cycle (24 h autocorrelation 0.92), so it does not need very long memory; the LSTM's advantage appears when information must be kept over long lags, as in the adding problem. Errors are largest in January (2.96 °C) and smallest in September (1.67 °C).

Data: 420,551 ten-minute readings → 70,091 hourly rows, 19 features after engineering (wind vector, day/year sine-cosine); 7 sensor error values (−9999) fixed; chronological 70/15/15 split, scaler fitted on train only, early stopping on validation, test used once.

## Data

Jena Climate dataset (Max Planck Institute for Biogeochemistry, 2009–2016), downloaded inside the notebooks from the TensorFlow datasets bucket. It is not stored in this repository.

## References

- S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation* 9(8), 1735–1780, 1997.
- F. A. Gers, J. Schmidhuber and F. Cummins, "Learning to Forget: Continual Prediction with LSTM," *Neural Computation* 12(10), 2000.

## AI-use disclosure

Generative AI (Claude) helped draft code and explanations. Every member ran the notebooks, checked the results and can explain each line of their own part.
