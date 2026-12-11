
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.graph_objects as go

from datetime import timedelta


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="TimeSeriesAI | Traffic Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 0%,
        rgba(0, 210, 255, 0.09), transparent 30%),
        #080E1C;
    color: #EAF2FF;
}

[data-testid="stSidebar"] {
    background: #0D1628;
    border-right: 1px solid #1D2A40;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #F0F6FF !important;
}

p, label {
    color: #A9B9D0;
}

.hero {
    padding: 32px;
    border-radius: 22px;
    background: linear-gradient(
        120deg,
        #10223A,
        #123B58,
        #12304B
    );
    border: 1px solid #24516D;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}

.hero h1 {
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 8px;
    color: white !important;
}

.hero p {
    font-size: 15px;
    color: #B9D9EA;
}

.hero-tag {
    display: inline-block;
    background: rgba(0, 220, 255, 0.13);
    color: #53E5FF;
    border: 1px solid rgba(83, 229, 255, 0.3);
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(
        145deg,
        #111F35,
        #101A2D
    );
    border: 1px solid #253B57;
    border-radius: 17px;
    padding: 21px;
    min-height: 125px;
}

.metric-label {
    color: #91A8C4;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #F0F7FF;
    font-size: 25px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-sub {
    color: #49DDF5;
    font-size: 11px;
    margin-top: 5px;
}

.section-title {
    font-size: 19px;
    font-weight: 700;
    color: #E8F3FF;
    margin-top: 30px;
    margin-bottom: 15px;
}

.info-card {
    background: #101C30;
    border: 1px solid #263B55;
    border-radius: 15px;
    padding: 20px;
    height: 100%;
}

.info-card h4 {
    color: #55DDF5;
    margin-bottom: 10px;
}

.info-card p {
    font-size: 13px;
    line-height: 1.7;
}

.status {
    color: #43E6B0;
    font-size: 12px;
    font-weight: 700;
}

div.stButton > button {
    background: linear-gradient(90deg, #00B8D9, #287CF0);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    font-weight: 700;
    width: 100%;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    border: none;
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 5px 22px rgba(0, 190, 240, 0.25);
}

div[data-testid="stFileUploader"] {
    background: #101C30;
    border: 1px dashed #31516F;
    border-radius: 14px;
    padding: 12px;
}

hr {
    border-color: #24354B;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD TRAINED MODEL AND SCALER
# =====================================================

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
    model_ready = True

except Exception as e:
    model_ready = False
    st.error(
        "Unable to load the trained RNN model or scaler. "
        "Check that both files exist in the repository."
    )
    st.exception(e)


# =====================================================
# 4. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 📡 TimeSeriesAI")

    st.caption("TRAFFIC INTELLIGENCE SYSTEM")

    st.divider()

    st.markdown("### Model Information")

    st.markdown("""
    **Architecture:** Vanilla RNN

    **Recurrent Units:** 64

    **Activation:** Tanh

    **Input Sequence:** 24 Hours

    **Forecast Horizon:** 1 Hour

    **Framework:** TensorFlow / Keras
    """)

    st.divider()

    st.markdown("### Project Information")

    st.markdown("""
    This application uses a trained
    Recurrent Neural Network to forecast
    future traffic volume from historical
    hourly observations.
    """)

    st.divider()

    st.markdown(
        '<span class="status">● MODEL CONFIGURATION: VANILLA RNN</span>',
        unsafe_allow_html=True
    )

    st.caption("TimeSeriesAI | Deep Learning Project")


# =====================================================
# 5. HERO SECTION
# =====================================================

st.markdown("""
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
""", unsafe_allow_html=True)


# =====================================================
# 6. MODEL STATUS CARDS
# =====================================================

c1, c2, c3, c4 = st.columns(4)

cards = [
    ("MODEL", "Vanilla RNN", "64 recurrent units"),
    ("INPUT WINDOW", "24 Hours", "Historical observations"),
    ("PREDICTION", "Next 1 Hour", "Forecast horizon"),
    ("FRAMEWORK", "TensorFlow", "Deep learning engine")
]

for col, card in zip([c1, c2, c3, c4], cards):

    with col:

        st.markdown(f"""
        <div class="metric-card">

            <div class="metric-label">{card[0]}</div>

            <div class="metric-value">{card[1]}</div>

            <div class="metric-sub">{card[2]}</div>

        </div>
        """, unsafe_allow_html=True)


# =====================================================
# 7. DATASET UPLOAD
# =====================================================

st.markdown(
    '<div class="section-title">01 / Data Input</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload your historical traffic dataset to generate "
    "a next-hour forecast."
)

uploaded_file = st.file_uploader(
    "Upload traffic dataset",
    type=["csv"],
    help="CSV must contain date_time and traffic_volume."
)


# =====================================================
# 8. FORECASTING FUNCTION
# =====================================================

def prepare_data(df):

    df = df.copy()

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

    df = df.sort_values("date_time")

    df = df.drop_duplicates(
        subset="date_time",
        keep="last"
    ).reset_index(drop=True)

    return df


def generate_forecast(df, model, scaler):

    timestamps = df["date_time"].to_numpy()

    breaks = np.where(
        np.diff(timestamps) != np.timedelta64(1, "h")
    )[0] + 1

    segments = np.split(
        np.arange(len(df)),
        breaks
    )

    valid_segments = [
        segment for segment in segments
        if len(segment) >= 24
    ]

    if not valid_segments:
        raise ValueError(
            "No continuous 24-hour sequence found."
        )

    latest_segment = valid_segments[-1]

    latest_indices = latest_segment[-24:]

    latest_data = df.iloc[latest_indices].copy()

    traffic_values = latest_data[
        ["traffic_volume"]
    ].values

    scaled_input = scaler.transform(
        traffic_values
    )

    X = scaled_input.reshape(1, 24, 1)

    prediction_scaled = model.predict(
        X,
        verbose=0
    )

    prediction = scaler.inverse_transform(
        prediction_scaled
    )[0][0]

    prediction = max(0, float(prediction))

    last_timestamp = latest_data[
        "date_time"
    ].iloc[-1]

    next_timestamp = (
        last_timestamp + timedelta(hours=1)
    )

    return prediction, next_timestamp, latest_data


# =====================================================
# 9. PREDICTION SECTION
# =====================================================

if uploaded_file is not None and model_ready:

    try:

        df = pd.read_csv(uploaded_file)

        required_columns = [
            "date_time",
            "traffic_volume"
        ]

        if not all(
            col in df.columns
            for col in required_columns
        ):

            st.error(
                "Dataset must contain date_time "
                "and traffic_volume columns."
            )

            st.stop()

        df = prepare_data(df)

        if len(df) < 24:

            st.error(
                "At least 24 valid observations are required."
            )

            st.stop()

        prediction, next_timestamp, latest_data = (
            generate_forecast(df, model, scaler)
        )

        st.markdown(
            '<div class="section-title">02 / Forecast Results</div>',
            unsafe_allow_html=True
        )

        a, b, c = st.columns(3)

        with a:

            st.markdown(f"""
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
            """, unsafe_allow_html=True)

        with b:

            st.markdown(f"""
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
            """, unsafe_allow_html=True)

        with c:

            st.markdown(f"""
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
            """, unsafe_allow_html=True)


        # =================================================
        # 10. INTERACTIVE CHART
        # =================================================

        st.markdown(
            '<div class="section-title">03 / Traffic Visualization</div>',
            unsafe_allow_html=True
        )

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
                marker=dict(size=5)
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
                    size=14,
                    symbol="diamond"
                )
            )
        )

        fig.update_layout(

            template="plotly_dark",

            height=420,

            paper_bgcolor="rgba(0,0,0,0)",

            plot_bgcolor="rgba(13,25,43,0.7)",

            font=dict(
                color="#DCEBFA",
                family="Inter"
            ),

            xaxis_title="Date and Time",

            yaxis_title="Traffic Volume",

            legend=dict(
                orientation="h",
                y=1.12
            ),

            margin=dict(
                l=15,
                r=15,
                t=45,
                b=15
            ),

            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


        # =================================================
        # 11. INPUT DATA TABLE
        # =================================================

        with st.expander(
            "Explore the 24 historical input observations"
        ):

            st.dataframe(
                latest_data,
                use_container_width=True,
                hide_index=True
            )


        # =================================================
        # 12. DOWNLOAD FORECAST
        # =================================================

        forecast_result = pd.DataFrame({

            "forecast_timestamp": [
                next_timestamp
            ],

            "predicted_traffic_volume": [
                prediction
            ]

        })

        csv = forecast_result.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(

            label="Download Forecast Result",

            data=csv,

            file_name="TimeSeriesAI_Forecast.csv",

            mime="text/csv"

        )

    except Exception as e:

        st.error(
            "Something went wrong while processing "
            "your dataset."
        )

        st.exception(e)


elif uploaded_file is None:

    st.markdown("""
    <div class="info-card">

        <h4>Ready for Traffic Analysis</h4>

        <p>
            Upload a historical traffic CSV to activate
            the forecasting engine. The system will process
            the latest 24 consecutive hourly observations
            and generate a prediction for the next hour.
        </p>

        <p>
            Supported format: CSV
        </p>

    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 13. FOOTER
# =====================================================

st.markdown("<br><br>", unsafe_allow_html=True)

st.divider()

st.markdown("""
<div style="text-align:center; padding:15px;">

    <div style="
        color:#4ADFF5;
        font-size:17px;
        font-weight:800;
        letter-spacing:2px;
    ">
        TIMESERIESAI
    </div>

    <p style="font-size:12px; color:#758AA5;">
        Powered by Vanilla Recurrent Neural Networks
        <br>
        Built with Python • TensorFlow • Streamlit
    </p>

</div>
""", unsafe_allow_html=True)
