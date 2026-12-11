
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.graph_objects as go

from datetime import timedelta
from pathlib import Path


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="TimeSeriesAI | Traffic Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(circle at 10% 0%,
        rgba(0,210,255,0.08), transparent 30%),
        #080E1C;
    color: #EAF2FF;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #0D1628;
    border-right: 1px solid #26364D;
}

h1, h2, h3 {
    color: #F0F6FF !important;
}

p, label {
    color: #A9B9D0;
}

.hero {
    background: linear-gradient(
        120deg,
        #10223A,
        #123B58,
        #12304B
    );
    border: 1px solid #24516D;
    border-radius: 22px;
    padding: 38px;
    margin-bottom: 28px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.15);
}

.hero-tag {
    display: inline-block;
    background: rgba(0,220,255,0.12);
    color: #53E5FF;
    border: 1px solid rgba(83,229,255,0.3);
    padding: 7px 14px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 18px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: clamp(30px, 4vw, 43px);
    font-weight: 800;
    margin: 0 0 12px 0;
}

.hero p {
    color: #B9D9EA;
    font-size: 15px;
    line-height: 1.8;
    max-width: 750px;
    margin: 0;
}

.metric-card {
    background: linear-gradient(
        145deg,
        #14243B,
        #101A2D
    );
    border: 1px solid #293F5C;
    border-radius: 17px;
    padding: 22px;
    min-height: 135px;
    margin-bottom: 10px;
    transition: 0.2s ease;
}

.metric-card:hover {
    border-color: #36CFF0;
    transform: translateY(-3px);
}

.metric-label {
    color: #91A8C4;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.2px;
}

.metric-value {
    color: #F0F7FF;
    font-size: 24px;
    font-weight: 800;
    margin-top: 15px;
    overflow-wrap: anywhere;
}

.metric-sub {
    color: #49DDF5;
    font-size: 11px;
    margin-top: 7px;
}

.section-heading {
    color: #E8F3FF;
    font-size: 19px;
    font-weight: 700;
    margin-top: 32px;
    margin-bottom: 15px;
}

.info-card {
    background: #101C30;
    border: 1px solid #263B55;
    border-radius: 17px;
    padding: 25px;
    margin-top: 12px;
}

.info-card h3 {
    color: #55DDF5;
    font-size: 17px;
}

.info-card p {
    color: #A9B9D0;
    font-size: 13px;
    line-height: 1.8;
}

.status-text {
    color: #43E6B0;
    font-size: 12px;
    font-weight: 700;
}

.footer {
    text-align: center;
    padding: 25px 10px;
    border-top: 1px solid #26364D;
    margin-top: 35px;
}

.footer-title {
    color: #4ADFF5;
    font-size: 19px;
    font-weight: 800;
    letter-spacing: 2px;
}

.footer-sub {
    color: #758AA5;
    font-size: 12px;
    line-height: 1.8;
    margin-top: 8px;
}

div.stButton > button {
    background: linear-gradient(90deg,#00B8D9,#287CF0);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 12px;
    transition: 0.2s;
}

div.stButton > button:hover {
    color: white;
    border: none;
    box-shadow: 0 5px 22px rgba(0,190,240,0.25);
}

div[data-testid="stFileUploader"] {
    background: #101C30;
    border: 1px dashed #31516F;
    border-radius: 14px;
    padding: 12px;
}

hr {
    border-color: #26364D;
}

</style>
""")


# =========================================================
# 3. LOAD MODEL AND SCALER
# =========================================================

@st.cache_resource
def load_artifacts():

    model_path = Path("traffic_rnn_model.keras")
    scaler_path = Path("traffic_scaler.pkl")

    if not model_path.exists():
        raise FileNotFoundError(
            "traffic_rnn_model.keras not found."
        )

    if not scaler_path.exists():
        raise FileNotFoundError(
            "traffic_scaler.pkl not found."
        )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    scaler = joblib.load(scaler_path)

    return model, scaler


try:

    model, scaler = load_artifacts()
    model_ready = True

except Exception as error:

    model_ready = False

    st.error("Unable to load the forecasting model.")

    st.code(str(error))


# =========================================================
# 4. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 📡 TimeSeriesAI")

    st.caption("TRAFFIC INTELLIGENCE SYSTEM")

    st.divider()

    st.markdown("### 🧠 Model Architecture")

    st.markdown("""
    **Model:** Vanilla RNN

    **Recurrent Units:** 64

    **Activation:** Tanh

    **Input Window:** 24 Hours

    **Prediction Horizon:** 1 Hour

    **Framework:** TensorFlow / Keras
    """)

    st.divider()

    st.markdown("### About")

    st.caption(
        "An end-to-end time series forecasting "
        "application powered by a Vanilla "
        "Recurrent Neural Network."
    )

    st.divider()

    st.markdown(
        '<div class="status-text">● VANILLA RNN MODEL</div>',
        unsafe_allow_html=True
    )

    st.caption("Deep Learning Project")


# =========================================================
# 5. HERO SECTION
# =========================================================

st.html("""
<div class="hero">

    <div class="hero-tag">
        DEEP LEARNING • TIME SERIES ANALYTICS
    </div>

    <h1>Traffic Intelligence</h1>

    <p>
        Understand historical traffic patterns and forecast
        the next hour using a trained Vanilla Recurrent
        Neural Network.
    </p>

</div>
""")


# =========================================================
# 6. MODEL INFORMATION CARDS
# =========================================================

st.html("""
<div class="section-heading">
    MODEL OVERVIEW
</div>
""")

col1, col2, col3, col4 = st.columns(4)

model_cards = [
    ("ARCHITECTURE", "Vanilla RNN", "64 recurrent units"),
    ("INPUT WINDOW", "24 Hours", "Historical observations"),
    ("FORECAST", "Next 1 Hour", "Prediction horizon"),
    ("FRAMEWORK", "TensorFlow", "Deep learning engine")
]

for col, card in zip(
    [col1, col2, col3, col4],
    model_cards
):

    with col:

        st.html(f"""
        <div class="metric-card">

            <div class="metric-label">
                {card[0]}
            </div>

            <div class="metric-value">
                {card[1]}
            </div>

            <div class="metric-sub">
                {card[2]}
            </div>

        </div>
        """)


# =========================================================
# 7. DATA UPLOAD
# =========================================================

st.html("""
<div class="section-heading">
    01 / DATA INPUT
</div>
""")

st.write(
    "Upload your historical traffic dataset "
    "to generate a next-hour forecast."
)

uploaded_file = st.file_uploader(
    "Upload Traffic Dataset",
    type=["csv"],
    help="Required columns: date_time and traffic_volume"
)


# =========================================================
# 8. DATA PREPROCESSING
# =========================================================

def prepare_data(df):

    df = df.copy()

    required_columns = [
        "date_time",
        "traffic_volume"
    ]

    if not all(
        col in df.columns
        for col in required_columns
    ):

        raise ValueError(
            "CSV must contain date_time and traffic_volume."
        )

    df["date_time"] = pd.to_datetime(
        df["date_time"],
        errors="coerce"
    )

    df["traffic_volume"] = pd.to_numeric(
        df["traffic_volume"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date_time", "traffic_volume"]
    )

    df = df.sort_values(
        "date_time"
    )

    df = df.drop_duplicates(
        subset="date_time",
        keep="last"
    )

    df = df.reset_index(drop=True)

    if len(df) < 24:

        raise ValueError(
            "At least 24 valid observations are required."
        )

    return df


# =========================================================
# 9. GENERATE FORECAST
# =========================================================

def generate_forecast(df, model, scaler):

    timestamps = df["date_time"].to_numpy()

    # Identify missing hourly intervals
    breaks = np.where(
        np.diff(timestamps) != np.timedelta64(1, "h")
    )[0] + 1

    segments = np.split(
        np.arange(len(df)),
        breaks
    )

    # Find continuous segments containing 24 hours
    valid_segments = [
        segment for segment in segments
        if len(segment) >= 24
    ]

    if not valid_segments:

        raise ValueError(
            "No continuous sequence of 24 hourly "
            "observations was found."
        )

    # Use the latest valid segment
    latest_segment = valid_segments[-1]

    latest_indices = latest_segment[-24:]

    latest_data = df.iloc[
        latest_indices
    ].copy()

    # Extract traffic volume
    traffic_values = latest_data[
        ["traffic_volume"]
    ].values

    # Standardize using training scaler
    scaled_input = scaler.transform(
        traffic_values
    )

    # RNN input shape: (1, 24, 1)
    X = scaled_input.reshape(
        1, 24, 1
    )

    # Generate prediction
    prediction_scaled = model.predict(
        X,
        verbose=0
    )

    # Inverse transformation
    prediction = scaler.inverse_transform(
        prediction_scaled.reshape(-1, 1)
    )[0][0]

    prediction = max(
        0,
        float(prediction)
    )

    last_timestamp = latest_data[
        "date_time"
    ].iloc[-1]

    next_timestamp = (
        last_timestamp + timedelta(hours=1)
    )

    return (
        prediction,
        next_timestamp,
        latest_data
    )


# =========================================================
# 10. FORECASTING INTERFACE
# =========================================================

if uploaded_file is not None and model_ready:

    try:

        df = pd.read_csv(uploaded_file)

        df = prepare_data(df)

        with st.spinner(
            "Analyzing historical traffic patterns..."
        ):

            prediction, next_timestamp, latest_data = (
                generate_forecast(
                    df,
                    model,
                    scaler
                )
            )

        st.success(
            "Traffic forecast generated successfully!"
        )

        # -------------------------------------------------
        # FORECAST METRICS
        # -------------------------------------------------

        st.html("""
        <div class="section-heading">
            02 / FORECAST RESULTS
        </div>
        """)

        c1, c2, c3 = st.columns(3)

        with c1:

            st.html(f"""
            <div class="metric-card">

                <div class="metric-label">
                    PREDICTED TRAFFIC
                </div>

                <div class="metric-value">
                    {prediction:,.0f}
                </div>

                <div class="metric-sub">
                    Estimated vehicles
                </div>

            </div>
            """)

        with c2:

            st.html(f"""
            <div class="metric-card">

                <div class="metric-label">
                    FORECAST DATE
                </div>

                <div class="metric-value">
                    {next_timestamp.strftime("%d %b %Y")}
                </div>

                <div class="metric-sub">
                    Next observation date
                </div>

            </div>
            """)

        with c3:

            st.html(f"""
            <div class="metric-card">

                <div class="metric-label">
                    FORECAST TIME
                </div>

                <div class="metric-value">
                    {next_timestamp.strftime("%H:%M")}
                </div>

                <div class="metric-sub">
                    One hour ahead
                </div>

            </div>
            """)


        # -------------------------------------------------
        # INTERACTIVE TRAFFIC GRAPH
        # -------------------------------------------------

        st.html("""
        <div class="section-heading">
            03 / TRAFFIC VISUALIZATION
        </div>
        """)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=latest_data["date_time"],
                y=latest_data["traffic_volume"],
                mode="lines+markers",
                name="Historical Traffic",
                line=dict(
                    color="#26D9F8",
                    width=3
                ),
                marker=dict(
                    size=6,
                    color="#26D9F8"
                )
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[next_timestamp],
                y=[prediction],
                mode="markers",
                name="RNN Prediction",
                marker=dict(
                    color="#FFB547",
                    size=15,
                    symbol="diamond"
                )
            )
        )

        fig.update_layout(

            template="plotly_dark",

            height=450,

            paper_bgcolor="rgba(0,0,0,0)",

            plot_bgcolor="#0D192B",

            font=dict(
                color="#DCEBFA",
                family="Inter"
            ),

            xaxis_title="Date and Time",

            yaxis_title="Traffic Volume",

            hovermode="x unified",

            legend=dict(
                orientation="h",
                y=1.12
            ),

            margin=dict(
                l=15,
                r=15,
                t=50,
                b=20
            )
        )

        fig.update_xaxes(
            showgrid=True,
            gridcolor="#24354B"
        )

        fig.update_yaxes(
            showgrid=True,
            gridcolor="#24354B",
            rangemode="tozero"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="traffic_forecast_chart"
        )


        # -------------------------------------------------
        # HISTORICAL INPUT DATA
        # -------------------------------------------------

        with st.expander(
            "View 24 historical input observations"
        ):

            st.dataframe(
                latest_data,
                use_container_width=True,
                hide_index=True
            )


        # -------------------------------------------------
        # DOWNLOAD FORECAST
        # -------------------------------------------------

        forecast_result = pd.DataFrame({

            "forecast_timestamp": [
                next_timestamp
            ],

            "predicted_traffic_volume": [
                prediction
            ]

        })

        csv_data = forecast_result.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(

            label="⬇ Download Forecast Result",

            data=csv_data,

            file_name="TimeSeriesAI_Forecast.csv",

            mime="text/csv"

        )

    except Exception as error:

        st.error(
            "Unable to generate the traffic forecast."
        )

        st.exception(error)


# =========================================================
# 11. EMPTY STATE
# =========================================================

elif uploaded_file is None:

    st.html("""
    <div class="info-card">

        <h3>✦ Ready for Traffic Analysis?</h3>

        <p>
            Upload a historical traffic CSV to activate
            the forecasting engine.
        </p>

        <p>
            The system will identify the latest 24
            consecutive hourly observations and
            generate a next-hour prediction.
        </p>

        <p>
            <b>Supported format:</b> CSV
            <br>
            <b>Required columns:</b>
            date_time, traffic_volume
        </p>

    </div>
    """)


# =========================================================
# 12. FOOTER
# =========================================================

st.html("""
<div class="footer">

    <div class="footer-title">
        TIMESERIESAI
    </div>

    <div class="footer-sub">
        Powered by Vanilla Recurrent Neural Networks
        <br>
        Built with Python • TensorFlow • Streamlit • Plotly
    </div>

</div>
""")
