# TimeSeriesAI - Traffic Volume Forecasting Using Vanilla RNN

An end-to-end time-series forecasting project that uses a Vanilla Recurrent Neural Network (RNN) to predict the next hour's traffic volume based on historical traffic observations.

## Project Overview

TimeSeriesAI analyzes historical traffic patterns and generates next-hour traffic predictions using a trained Vanilla RNN.

The project also includes an interactive analytics dashboard built with Streamlit.

## Key Features

- Next-hour traffic volume forecasting.
- Vanilla RNN with 64 recurrent units.
- 24-hour historical input sequence.
- Interactive traffic visualization.
- Actual vs predicted comparison.
- Traffic distribution and anomaly analysis.
- Model monitoring and forecast CSV export.

## Model Architecture

| Parameter | Configuration |
|---|---|
| Model | Vanilla RNN |
| Recurrent Units | 64 |
| Activation | Tanh |
| Input Window | 24 Hours |
| Prediction Horizon | 1 Hour |
| Framework | TensorFlow / Keras |

## Technologies Used

- Python
- TensorFlow and Keras
- NumPy and Pandas
- Scikit-learn
- Plotly
- Streamlit

## Project Structure

```text
TimeSeriesAI/
│
├── app.py
├── requirements.txt
├── README.md
├── traffic_rnn_model.keras
└── traffic_scaler.pkl
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run the application**

```bash
streamlit run app.py
```

Upload the Metro Interstate Traffic Volume dataset to generate predictions.

## Evaluation Metrics

| Metric   | Score  |
|----------|--------|
| MAE      |176.56  |
| RMSE     |249.33  |
| R² Score |0.9845  |

*Results from the initial model evaluation.*
