
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.graph_objects as go
import plotly.express as px
import time

from pathlib import Path
from datetime import timedelta
from plotly.subplots import make_subplots


# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="TimeSeriesAI | Predictive Insights",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# DESIGN SYSTEM
# =========================================================

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #080D16;
    color: #E8F1FA;
    font-family: Inter, sans-serif;
}

.block-container {
    max-width: 1600px;
    padding: 1.5rem 2rem;
}

header, footer {visibility:hidden;}

.topbar {
    background: #111B29;
    border: 1px solid #253449;
    border-radius: 13px;
    padding: 16px 22px;
    margin-bottom: 18px;
}

.brand {
    color: #F4F8FF;
    font-size: 19px;
    font-weight: 800;
    letter-spacing: 0.5px;
}

.brand span {color:#38CFF0;}

.brand-sub {
    color:#A7B5C6;
    font-size:12px;
    letter-spacing:1px;
}

.panel {
    background: #111C2B;
    border: 1px solid #293A50;
    border-radius: 12px;
    padding: 17px;
    height: 100%;
}

.panel-title {
    color:#EDF5FF;
    font-size:13px;
    font-weight:700;
    letter-spacing:0.5px;
    margin-bottom:13px;
}

.panel-subtitle {
    color:#8EA1B8;
    font-size:10px;
    letter-spacing:1px;
    margin-top:4px;
}

.kpi {
    background: linear-gradient(140deg,#15263A,#111B29);
    border:1px solid #293E56;
    border-radius:11px;
    padding:15px;
    min-height:105px;
}

.kpi-label {
    font-size:10px;
    color:#A3B3C5;
    font-weight:600;
    letter-spacing:0.8px;
}

.kpi-value {
    font-size:25px;
    color:#F3F8FF;
    font-weight:800;
    margin-top:10px;
}

.kpi-note {
    font-size:10px;
    color:#36D6BB;
    margin-top:4px;
}

.section-label {
    font-size:11px;
    color:#6F829B;
    letter-spacing:1.4px;
    font-weight:700;
    margin:22px 0 10px 2px;
}

.health-value {
    font-size:21px;
    font-weight:800;
    color:#E9F5FF;
}

.health-label {
    font-size:10px;
    color:#8FA3B9;
}

.live-row {
    border-bottom:1px solid #27384B;
    padding:9px 0;
    font-size:11px;
    color:#C2D1E0;
}

.live-row span {
    color:#36D9BB;
}

.status {
    color:#39DBB5;
    font-size:11px;
    font-weight:700;
}

div[data-testid="stFileUploader"] {
    background:#111C2B;
    border:1px dashed #344D69;
    border-radius:10px;
    padding:10px;
}

.stButton button, .stDownloadButton button {
    background:linear-gradient(90deg,#087FAF,#16BBD4);
    color:white;
    border:0;
    border-radius:8px;
    font-weight:700;
}

[data-testid="stMetric"] {
    background:transparent;
}

hr {
    border-color:#26374B;
}
</style>
""")


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource
def load_artifacts():

    model = tf.keras.models.load_model(
        "traffic_rnn_model.keras",
        compile=False
    )

    scaler = joblib.load("traffic_scaler.pkl")

    return model, scaler


try:
    model, scaler = load_artifacts()
    MODEL_READY = True

except Exception as e:
    MODEL_READY = False
    model = None
    scaler = None
    st.error(f"Model loading failed: {e}")


# =========================================================
# TOP NAVIGATION
# =========================================================

nav1, nav2, nav3, nav4 = st.columns([2.7, 1.1, 1.1, 1.1])

with nav1:
    st.html("""
    <div class="topbar">
        <div class="brand">
            ◈ TIMESERIES<span>AI</span>
        </div>
        <div class="brand-sub">
            PREDICTIVE TRAFFIC INTELLIGENCE DASHBOARD
        </div>
    </div>
    """)

with nav2:
    st.selectbox(
        "VIEW",
        ["Traffic Analytics"],
        label_visibility="collapsed"
    )

with nav3:
    st.selectbox(
        "MODEL",
        ["Vanilla RNN"],
        label_visibility="collapsed"
    )

with nav4:
    st.selectbox(
        "SOURCE",
        ["Uploaded CSV"],
        label_visibility="collapsed"
    )


# =========================================================
# DATA UPLOAD
# =========================================================

st.html('<div class="section-label">DATA SOURCE / INPUT</div>')

uploaded_file = st.file_uploader(
    "Upload Metro Interstate Traffic Dataset",
    type=["csv"],
    label_visibility="collapsed"
)


# =========================================================
# EMPTY DASHBOARD
# =========================================================

if uploaded_file is None:

    st.html("""
    <div class="panel" style="text-align:center;padding:65px 20px;">
        <div style="font-size:45px;color:#35D3EF;">◈</div>
        <h2 style="color:#EFF7FF;">Traffic Intelligence Platform</h2>
        <p style="color:#91A6BD;font-size:13px;">
            Upload your historical traffic dataset to activate
            the Vanilla RNN predictive analytics dashboard.
        </p>
        <p style="color:#36CDBB;font-size:11px;">
            24-HOUR INPUT WINDOW &nbsp; • &nbsp;
            1-HOUR FORECAST &nbsp; • &nbsp;
            VANILLA RNN
        </p>
    </div>
    """)

    st.stop()


if not MODEL_READY:
    st.error("The trained model or scaler is unavailable.")
    st.stop()


# =========================================================
# DATA PREPROCESSING
# =========================================================

try:

    df = pd.read_csv(uploaded_file)

    required = ["date_time", "traffic_volume"]

    if not all(c in df.columns for c in required):
        st.error("Required columns: date_time, traffic_volume")
        st.stop()

    df["date_time"] = pd.to_datetime(
        df["date_time"], errors="coerce"
    )

    df["traffic_volume"] = pd.to_numeric(
        df["traffic_volume"], errors="coerce"
    )

    df = df.dropna(
        subset=["date_time", "traffic_volume"]
    )

    df = df.sort_values("date_time")

    df = df.drop_duplicates(
        subset="date_time", keep="last"
    ).reset_index(drop=True)

    if len(df) < 24:
        st.error("At least 24 valid observations are required.")
        st.stop()

except Exception as e:
    st.error(f"Dataset processing error: {e}")
    st.stop()


# =========================================================
# CONTINUOUS HOURLY SEGMENTS
# =========================================================

timestamps = df["date_time"].to_numpy()

breaks = np.where(
    np.diff(timestamps) != np.timedelta64(1, "h")
)[0] + 1

segments = np.split(np.arange(len(df)), breaks)

valid_segments = [
    s for s in segments if len(s) >= 24
]

if not valid_segments:
    st.error("No continuous 24-hour sequence found.")
    st.stop()

latest_segment = valid_segments[-1]

latest_data = df.iloc[
    latest_segment[-24:]
].copy()


# =========================================================
# RNN PREDICTION
# =========================================================

traffic_input = latest_data[
    ["traffic_volume"]
].values

scaled_input = scaler.transform(traffic_input)

X = scaled_input.reshape(1, 24, 1)

start_time = time.perf_counter()

prediction_scaled = model.predict(
    X, verbose=0
)

inference_time = (
    time.perf_counter() - start_time
) * 1000

prediction = scaler.inverse_transform(
    prediction_scaled.reshape(-1, 1)
)[0][0]

prediction = max(0, float(prediction))

next_timestamp = (
    latest_data["date_time"].iloc[-1]
    + timedelta(hours=1)
)


# =========================================================
# HISTORICAL PREDICTIONS FOR ANALYTICS
# =========================================================

history_predictions = []

for i in range(24):

    window = df.iloc[
        latest_segment[-48+i:-24+i] if False else
        latest_segment[max(0, len(latest_segment)-48+i):
                       len(latest_segment)-24+i]
    ]

    # Build valid 24-hour input windows
    if len(window) == 24:

        scaled = scaler.transform(
            window[["traffic_volume"]].values
        )

        pred = model.predict(
            scaled.reshape(1, 24, 1),
            verbose=0
        )

        original = scaler.inverse_transform(
            pred.reshape(-1, 1)
        )[0][0]

        actual_index = latest_segment[
            len(latest_segment)-24+i
        ]

        history_predictions.append({
            "date_time": df.iloc[actual_index]["date_time"],
            "actual": df.iloc[actual_index]["traffic_volume"],
            "predicted": max(0, float(original))
        })

prediction_df = pd.DataFrame(history_predictions)


# =========================================================
# DASHBOARD KPI SECTION
# =========================================================

st.html('<div class="section-label">PREDICTIVE OVERVIEW</div>')

if len(prediction_df):

    mae = np.mean(
        np.abs(
            prediction_df["actual"] -
            prediction_df["predicted"]
        )
    )

else:
    mae = np.nan

k1, k2, k3, k4 = st.columns(4)

kpis = [
    ("NEXT-HOUR FORECAST", f"{prediction:,.0f}", "Estimated vehicles"),
    ("MODEL ARCHITECTURE", "Vanilla RNN", "64 recurrent units"),
    ("DATA PROCESSED", f"{len(df):,}", "Valid observations"),
    ("INFERENCE TIME", f"{inference_time:.1f} ms", "Prediction execution")
]

for col, item in zip([k1, k2, k3, k4], kpis):

    with col:

        st.html(f"""
        <div class="kpi">
            <div class="kpi-label">{item[0]}</div>
            <div class="kpi-value">{item[1]}</div>
            <div class="kpi-note">{item[2]}</div>
        </div>
        """)


# =========================================================
# NEURAL NETWORK ARCHITECTURE VISUALIZATION
# =========================================================

st.html('<div class="section-label">MODEL ARCHITECTURE / ANALYTICS</div>')

left, right = st.columns([1.65, 1])

with left:

    st.html("""
    <div class="panel">
        <div class="panel-title">
            VANILLA RNN ARCHITECTURE
        </div>
        <div class="panel-subtitle">
            24 INPUT TIMESTEPS → RECURRENT HIDDEN STATE → OUTPUT
        </div>
    </div>
    """)

    # Visual representation of recurrent processing
    fig = go.Figure()

    layers = {
        "Input": [0.2, 0.4, 0.6, 0.8],
        "Hidden": [0.15, 0.3, 0.45, 0.6, 0.75, 0.9],
        "Output": [0.4, 0.6]
    }

    x_positions = {
        "Input": 0.1,
        "Hidden": 0.5,
        "Output": 0.9
    }

    # Connections
    for y1 in layers["Input"]:
        for y2 in layers["Hidden"]:
            fig.add_trace(go.Scatter(
                x=[0.1, 0.5],
                y=[y1, y2],
                mode="lines",
                line=dict(color="rgba(39,181,221,0.22)", width=1),
                showlegend=False,
                hoverinfo="skip"
            ))

    for y1 in layers["Hidden"]:
        for y2 in layers["Output"]:
            fig.add_trace(go.Scatter(
                x=[0.5, 0.9],
                y=[y1, y2],
                mode="lines",
                line=dict(color="rgba(45,216,192,0.3)", width=1),
                showlegend=False,
                hoverinfo="skip"
            ))

    for name, ys in layers.items():

        fig.add_trace(go.Scatter(
            x=[x_positions[name]] * len(ys),
            y=ys,
            mode="markers",
            marker=dict(
                size=17,
                color=(
                    "#32BEEB" if name == "Input"
                    else "#24CBB9" if name == "Hidden"
                    else "#B4EA57"
                ),
                line=dict(color="#D8F8FF", width=1)
            ),
            name=name,
            hovertemplate=name + "<extra></extra>"
        ))

    for x, label in [
        (0.1, "INPUT"),
        (0.5, "RECURRENT LAYER"),
        (0.9, "OUTPUT")
    ]:
        fig.add_annotation(
            x=x, y=0.02,
            text=label,
            showarrow=False,
            font=dict(color="#B8C9DB", size=10)
        )

    fig.update_layout(
        template="plotly_dark",
        height=285,
        margin=dict(l=10, r=10, t=15, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            visible=False,
            range=[0, 1]
        ),
        yaxis=dict(
            visible=False,
            range=[0, 1]
        ),
        legend=dict(
            orientation="h",
            y=1.1,
            font=dict(size=10)
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="architecture"
    )


with right:

    st.html("""
    <div class="panel">
        <div class="panel-title">
            PREDICTION VS ACTUAL
        </div>
    </div>
    """)

    if len(prediction_df):

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=["Actual", "Predicted"],
            y=[
                prediction_df["actual"].mean(),
                prediction_df["predicted"].mean()
            ],
            marker_color=["#2299E8", "#26CDB8"]
        ))

        fig.update_layout(
            template="plotly_dark",
            height=285,
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            yaxis_title="Traffic Volume"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="actual_predicted"
        )


# =========================================================
# TRAFFIC TREND AND DISTRIBUTION
# =========================================================

st.html('<div class="section-label">TRAFFIC INTELLIGENCE / PATTERN ANALYSIS</div>')

c1, c2, c3 = st.columns([1.55, 0.8, 0.8])

with c1:

    st.html("""
    <div class="panel">
        <div class="panel-title">
            TRAFFIC VOLUME OVER TIME
        </div>
    </div>
    """)

    trend = df.tail(300)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=trend["date_time"],
        y=trend["traffic_volume"],
        mode="lines",
        name="Traffic Volume",
        line=dict(color="#24C5F0", width=2),
        fill="tozeroy",
        fillcolor="rgba(36,197,240,0.10)"
    ))

    fig.add_trace(go.Scatter(
        x=[next_timestamp],
        y=[prediction],
        mode="markers",
        name="Forecast",
        marker=dict(
            color="#C5E95A",
            size=12,
            symbol="diamond"
        )
    ))

    fig.update_layout(
        template="plotly_dark",
        height=290,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend=dict(orientation="h", y=1.12)
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="traffic_trend"
    )


with c2:

    st.html("""
    <div class="panel">
        <div class="panel-title">
            TRAFFIC DISTRIBUTION
        </div>
    </div>
    """)

    bins = pd.cut(
        df["traffic_volume"],
        bins=[-1, 2000, 4000, 6000, np.inf],
        labels=["Low", "Moderate", "High", "Very High"]
    )

    counts = bins.value_counts()

    fig = go.Figure(go.Pie(
        labels=counts.index.astype(str),
        values=counts.values,
        hole=0.65,
        marker=dict(
            colors=["#35B8E8", "#25C9B6", "#A4DF56", "#F1B74B"]
        ),
        textinfo="percent"
    ))

    fig.update_layout(
        template="plotly_dark",
        height=290,
        showlegend=True,
        margin=dict(l=0, r=0, t=15, b=5),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(font=dict(size=9))
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="distribution"
    )


with c3:

    st.html("""
    <div class="panel">
        <div class="panel-title">
            ANOMALY ANALYSIS
        </div>
    </div>
    """)

    q1 = df["traffic_volume"].quantile(0.25)
    q3 = df["traffic_volume"].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    anomalies = df[
        (df["traffic_volume"] < lower) |
        (df["traffic_volume"] > upper)
    ]

    normal_count = len(df) - len(anomalies)

    fig = go.Figure(go.Pie(
        labels=["Normal", "Anomalous"],
        values=[normal_count, len(anomalies)],
        hole=0.65,
        marker=dict(
            colors=["#2399E8", "#25C9B6"]
        ),
        textinfo="percent"
    ))

    fig.update_layout(
        template="plotly_dark",
        height=290,
        showlegend=True,
        margin=dict(l=0, r=0, t=15, b=5),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(font=dict(size=9))
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="anomalies"
    )

    st.caption(
        f"{len(anomalies):,} statistical outliers detected"
    )


# =========================================================
# LIVE INFERENCE FEED AND MODEL HEALTH
# =========================================================

st.html('<div class="section-label">INFERENCE MONITORING / SYSTEM STATUS</div>')

bottom1, bottom2 = st.columns([1.5, 1])

with bottom1:

    st.html("""
    <div class="panel">
        <div class="panel-title">
            LIVE INFERENCE FEED
        </div>
    </div>
    """)

    if len(prediction_df):

        feed = prediction_df.tail(8).copy()

        feed["error"] = (
            feed["actual"] - feed["predicted"]
        ).abs()

        feed["confidence"] = (
            100 - (
                feed["error"] /
                feed["actual"].abs().clip(lower=1)
            ) * 100
        ).clip(0, 100)

        feed = feed.sort_values(
            "date_time", ascending=False
        )

        st.dataframe(
            feed.rename(columns={
                "date_time": "Timestamp",
                "actual": "Actual",
                "predicted": "Prediction",
                "error": "Absolute Error",
                "confidence": "Agreement (%)"
            }),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Agreement (%)": st.column_config.ProgressColumn(
                    "Agreement (%)",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%"
                )
            }
        )

    else:
        st.info("Prediction history is not available.")


with bottom2:

    st.html("""
    <div class="panel">
        <div class="panel-title">
            MODEL HEALTH MONITOR
        </div>
    </div>
    """)

    h1, h2 = st.columns(2)

    with h1:
        st.html(f"""
        <div class="health-label">MODEL STATUS</div>
        <div class="health-value" style="color:#35D9B5;">
            ONLINE
        </div>
        """)

    with h2:
        st.html("""
        <div class="health-label">INPUT WINDOW</div>
        <div class="health-value">24 / 24</div>
        """)

    st.divider()

    st.metric(
        "Inference latency",
        f"{inference_time:.2f} ms"
    )

    st.metric(
        "Prediction MAE (last available windows)",
        f"{mae:.2f}" if not np.isnan(mae) else "N/A"
    )

    st.progress(1.0)

    st.caption(
        "Input sequence validated • Model loaded • Forecast generated"
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.html("""
<div style="
    text-align:center;
    padding:18px;
    color:#8094AA;
    font-size:11px;
">
    <b style="color:#39D5EF;letter-spacing:2px;">
        TIMESERIESAI
    </b>
    <br><br>
    Powered by Vanilla Recurrent Neural Networks
    <br>
    Python • TensorFlow • Streamlit • Plotly
</div>
""")
