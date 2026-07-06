import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import io
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Road Accident Risk Analytics Dashboard",
    page_icon=" ",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>

[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #020818 0%, #041230 50%, #071a45 100%);
    color: #ffffff !important;
    font-family: 'Segoe UI', -apple-system, sans-serif;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #030d24 0%, #05163a 100%) !important;
    border-right: 1px solid #00c8ff33;
}
[data-testid="stHeader"] { background: transparent; }


h1, h2, h3, h4, h5, h6, p, label, span, li {
    color: #ffffff !important;
}

div[data-testid="stWidgetLabel"] p,
label[data-testid="stWidgetLabel"],
div[data-testid="stWidgetLabel"] label {
    color: #ffffff !important;
    font-weight: 600 !important;
    font-size: 0.98rem !important;
}

div[data-baseweb="select"] > div {
    background-color: #0a1f60 !important;
    border-color: #00c8ff55 !important;
}
div[data-baseweb="select"] * {
    color: #ffffff !important;
    background-color: transparent !important;
}
div[data-baseweb="select"] > div > div {
    background-color: #0a1f60 !important;
}
div[data-baseweb="select"] svg {
    fill: #00c8ff !important;
}
div[data-baseweb="select"] input {
    color: #ffffff !important;
    caret-color: #ffffff !important;
}

div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
div[data-baseweb="popover"] > div > div {
    background-color: #0a1f60 !important;
    border: 1px solid #00c8ff55 !important;
}

/* List container */
ul[data-baseweb="menu"],
div[role="listbox"],
ul[role="listbox"] {
    background-color: #0a1f60 !important;
    border: 1px solid #00c8ff55 !important;
}

/* Each list item */
li[role="option"],
ul[data-baseweb="menu"] li,
div[role="option"] {
    background-color: #0a1f60 !important;
    color: #ffffff !important;
}
li[role="option"]:hover,
ul[data-baseweb="menu"] li:hover,
div[role="option"]:hover {
    background-color: #1a3a8a !important;
    color: #00c8ff !important;
}
li[aria-selected="true"],
div[aria-selected="true"] {
    background-color: #0d2878 !important;
    color: #00c8ff !important;
}

/* Text inside list items */
li[role="option"] span,
li[role="option"] div,
ul[data-baseweb="menu"] li span,
div[role="option"] span {
    color: #ffffff !important;
    background-color: transparent !important;
}

/* Catch-all for any nested popover content */
[data-baseweb="popover"] span,
[data-baseweb="popover"] div,
[data-baseweb="popover"] p,
[data-baseweb="popover"] li {
    color: #ffffff !important;
}
[data-baseweb="popover"] li:hover span,
[data-baseweb="popover"] li:hover div {
    color: #00c8ff !important;
}

span[data-baseweb="tag"] {
    background-color: #1a4aaa !important;
    border: 1px solid #00c8ff66 !important;
}
span[data-baseweb="tag"] span {
    color: #ffffff !important;
}
/* The × close button on tags */
span[data-baseweb="tag"] button,
span[data-baseweb="tag"] svg {
    color: #ffffff !important;
    fill: #ffffff !important;
}

div[data-baseweb="input"],
div[data-baseweb="multi-select"] {
    background-color: #0a1f60 !important;
    border-color: #00c8ff55 !important;
}
div[data-baseweb="multi-select"] > div {
    background-color: #0a1f60 !important;
}

div[data-testid="stSlider"] div {
    color: #ffffff !important;
}
div[data-testid="stSlider"] p {
    color: #ffffff !important;
}

div[data-testid="stFileUploaderDropzone"] div {
    color: #ffffff !important;
}
div[data-testid="stFileUploaderDropzone"] {
    background-color: #0a1f60 !important;
    border: 1px dashed #00c8ff55 !important;
}
div[data-testid="stFileUploaderFileName"] {
    color: #00c8ff !important;
    font-weight: 600;
}
small[data-testid="stHelpText"] {
    color: #e2eafc !important;
}

button[data-baseweb="tab"] p {
    color: #aabbcc !important;
    font-weight: 500;
}
button[aria-selected="true"] p {
    color: #00c8ff !important;
    font-weight: 700;
}

.kpi-container {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 20px;
    margin: 20px 0 30px 0;
}
.kpi-card {
    background: linear-gradient(135deg, rgba(10,32,96,0.85) 0%, rgba(5,16,50,0.95) 100%);
    border: 1px solid rgba(0,200,255,0.35);
    border-radius: 14px;
    padding: 22px 16px;
    text-align: center;
    box-shadow: 0 6px 25px rgba(0,100,255,0.18);
    transition: transform 0.2s ease;
}
.kpi-card:hover {
    transform: translateY(-2px);
    border-color: #00c8ff;
}
.kpi-icon { font-size: 2rem; margin-bottom: 6px; }
.kpi-label { font-size: 0.8rem; color: #9bc5ff !important; text-transform: uppercase; letter-spacing: 1.2px; font-weight: 600; }
.kpi-value { font-size: 2rem; font-weight: 800; color: #00c8ff !important; margin: 6px 0; text-shadow: 0 0 10px rgba(0,200,255,0.2); }
.kpi-sub { font-size: 0.78rem; color: #aabbcc !important; }

.section-header {
    font-size: 1.35rem; font-weight: 700; color: #00c8ff !important;
    border-left: 5px solid #00c8ff; padding-left: 12px;
    margin: 35px 0 20px 0; text-transform: uppercase; letter-spacing: 1.5px;
    text-shadow: 0 0 8px rgba(0,200,255,0.2);
}
.instruction-box {
    background: rgba(6,18,52,0.85);
    border: 1px solid rgba(0,180,255,0.4);
    border-radius: 12px;
    padding: 25px;
    margin: 20px 0;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.prediction-container-fix {
    padding: 10px;
    border-radius: 8px;
}
.prediction-container-fix p,
.prediction-container-fix span,
.prediction-container-fix div {
    color: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)

CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,10,30,0.45)",
    font=dict(color="#ffffff", family="Segoe UI", size=11),
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.08)",
        linecolor="rgba(0,180,255,0.3)",
        title=dict(font=dict(color="#ffffff", size=11)),
        tickfont=dict(color="#e2eafc")
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.08)",
        linecolor="rgba(0,180,255,0.3)",
        title=dict(font=dict(color="#ffffff", size=11)),
        tickfont=dict(color="#e2eafc")
    ),
    margin=dict(t=50, b=40, l=40, r=30),
)


@st.cache_data(show_spinner=False)
def load_and_preprocess_dataset(file_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(file_bytes))
    df.columns = df.columns.str.strip()

    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%m/%d/%Y", "%d-%m-%Y"):
        try:
            df["Accident Date"] = pd.to_datetime(df["Accident Date"], format=fmt)
            break
        except Exception:
            pass

    for col in ["Number_of_Casualties", "Number_of_Vehicles", "Speed_limit", "Latitude", "Longitude"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna("Unknown")

    df.fillna(0, inplace=True)
    return df

@st.cache_resource(show_spinner=False)
def optimize_and_train_model(df_train: pd.DataFrame, tracking_features: list, target_class: str):
    working_slice = df_train[tracking_features + [target_class]].dropna()

    encoders = {}
    encoded_df = working_slice.copy()
    for col in encoded_df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        encoded_df[col] = le.fit_transform(encoded_df[col].astype(str))
        encoders[col] = le

    X = encoded_df[tracking_features]
    y = encoded_df[target_class]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    rf_model = RandomForestClassifier(
        n_estimators=120, max_depth=10, random_state=42, n_jobs=-1
    )
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    return rf_model, encoders, acc, X_train.columns.tolist()


st.markdown("""
<div style="text-align:center; padding: 25px 0 10px 0;">
  <h1 style="font-size:2.8rem; font-weight:800;
             background:linear-gradient(90deg,#00c8ff,#4466ff,#00ffcc);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;
             margin-bottom:6px;">
    🚨 Road Accident Risk Intelligence Dashboard
  </h1>
  <p style="color:#00c8ff !important; font-size:1.05rem; letter-spacing:1.5px;
            font-weight:600; text-transform: uppercase;">
    Dynamic Analytical Matrix & Predictive Engine
  </p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 📂 Data Repository Pipeline")
    uploaded_file = st.file_uploader(
        "Upload Historical Accident CSV",
        type=["csv"],
        help="Accepts standard transactional log files."
    )

if not uploaded_file:
    st.markdown("---")
    st.markdown("""
    <div class="instruction-box">
        <h3 style="color:#00c8ff !important; margin-top:0; font-weight:700;">
            💡 System Activation Pending
        </h3>
        <p style="font-size:1.05rem; line-height:1.6;">
            Welcome Operational Director. Please upload your road accident dataset
            using the left panel file widget to initialize deep analytics layouts.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

raw_data_bytes = uploaded_file.read()
df = load_and_preprocess_dataset(raw_data_bytes)

with st.sidebar:
    st.markdown("---")
    st.markdown("### 🎛️ Real-Time Filter Matrix")

    selected_years = st.multiselect(
        "📅 Reporting Year",
        sorted(df["Year"].dropna().unique().astype(int).tolist()) if "Year" in df.columns else [],
        default=sorted(df["Year"].dropna().unique().astype(int).tolist()) if "Year" in df.columns else []
    )
    selected_months = st.multiselect(
        "📆 Target Month",
        sorted(df["Month"].dropna().unique().tolist()) if "Month" in df.columns else [],
        default=sorted(df["Month"].dropna().unique().tolist()) if "Month" in df.columns else []
    )
    selected_sevs = st.multiselect(
        "⚠️ Severity Classification",
        sorted(df["Accident_Severity"].dropna().unique().tolist()) if "Accident_Severity" in df.columns else [],
        default=sorted(df["Accident_Severity"].dropna().unique().tolist()) if "Accident_Severity" in df.columns else []
    )
    selected_weather = st.multiselect(
        "🌦️ Atmospheric Conditions",
        sorted(df["Weather_Conditions"].dropna().unique().tolist()) if "Weather_Conditions" in df.columns else [],
        default=sorted(df["Weather_Conditions"].dropna().unique().tolist()) if "Weather_Conditions" in df.columns else []
    )
    selected_area = st.multiselect(
        "🏙️ Urban/Rural Focus",
        sorted(df["Urban_or_Rural_Area"].dropna().unique().tolist()) if "Urban_or_Rural_Area" in df.columns else [],
        default=sorted(df["Urban_or_Rural_Area"].dropna().unique().tolist()) if "Urban_or_Rural_Area" in df.columns else []
    )
    selected_vehicle = st.multiselect(
        "🚙 Primary Vehicle Type",
        sorted(df["Vehicle_Type"].dropna().unique().tolist()) if "Vehicle_Type" in df.columns else [],
        default=sorted(df["Vehicle_Type"].dropna().unique().tolist()) if "Vehicle_Type" in df.columns else []
    )


filtered_df = df.copy()
if selected_years:   filtered_df = filtered_df[filtered_df["Year"].isin(selected_years)]
if selected_months:  filtered_df = filtered_df[filtered_df["Month"].isin(selected_months)]
if selected_sevs:    filtered_df = filtered_df[filtered_df["Accident_Severity"].isin(selected_sevs)]
if selected_weather: filtered_df = filtered_df[filtered_df["Weather_Conditions"].isin(selected_weather)]
if selected_area:    filtered_df = filtered_df[filtered_df["Urban_or_Rural_Area"].isin(selected_area)]
if selected_vehicle: filtered_df = filtered_df[filtered_df["Vehicle_Type"].isin(selected_vehicle)]

if filtered_df.empty:
    st.error("No records match your selected filter criteria. Please expand your selections in the sidebar.")
    st.stop()

total_accidents = len(filtered_df)
total_casualties    = int(filtered_df["Number_of_Casualties"].sum()) if "Number_of_Casualties" in filtered_df.columns else 0
mean_speed_zone     = round(filtered_df["Speed_limit"].mean(), 1)    if "Speed_limit"          in filtered_df.columns else 0.0
primary_weather     = filtered_df["Weather_Conditions"].value_counts().idxmax() if "Weather_Conditions" in filtered_df.columns else "N/A"
top_vehicle         = filtered_df["Vehicle_Type"].value_counts().idxmax()        if "Vehicle_Type"       in filtered_df.columns else "N/A"

st.markdown(f"""
<div class="kpi-container">
    <div class="kpi-card">
        <div class="kpi-icon">🚗</div>
        <div class="kpi-label">Total Accidents</div>
        <div class="kpi-value">{total_accidents:,}</div>
        <div class="kpi-sub">Active workspace log records</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon">🏥</div>
        <div class="kpi-label">Total Casualties</div>
        <div class="kpi-value">{total_casualties:,}</div>
        <div class="kpi-sub">Avg {total_casualties/max(total_accidents,1):.2f} per incident</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon">⚡</div>
        <div class="kpi-label">Mean Speed Limit</div>
        <div class="kpi-value">{mean_speed_zone} mph</div>
        <div class="kpi-sub">Regulatory speed zone setting</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon">🌧️</div>
        <div class="kpi-label">Modal Weather Condition</div>
        <div class="kpi-value" style="font-size:1.15rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{primary_weather[:22]}</div>
        <div class="kpi-sub">Highest distribution frequency</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon">🚚</div>
        <div class="kpi-label">Primary Vehicle Type</div>
        <div class="kpi-value" style="font-size:1.15rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{top_vehicle[:22]}</div>
        <div class="kpi-sub">Dominant crash participant</div>
    </div>
</div>
""", unsafe_allow_html=True)

tab_trends, tab_deepdive, tab_ai = st.tabs([
    "📈 Operational Trends", "🔍 Deep Dive Contexts", "🤖 AI Predictive Engine"
])

with tab_trends:
    st.markdown('<div class="section-header">📈 Temporal Distribution Matrix</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if "Year" in filtered_df.columns:
            df_y = filtered_df.groupby("Year").size().reset_index(name="Accidents")
            df_y["Year"] = df_y["Year"].astype(str)
            fig = px.bar(df_y, x="Year", y="Accidents",
                         title="Accident Outflow by Calendar Year",
                         color="Accidents", color_continuous_scale="Blues")
            fig.update_layout(**CHART_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        if "Accident_Severity" in filtered_df.columns:
            df_s = filtered_df["Accident_Severity"].value_counts().reset_index()
            df_s.columns = ["Severity", "Volume"]
            fig = px.pie(df_s, names="Severity", values="Volume",
                         title="Severity Matrix Composition Profile",
                         color_discrete_sequence=["#ff3333", "#ffaa00", "#00cc88"])
            fig.update_layout(**CHART_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        if "Month" in filtered_df.columns:
            m_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec",
                       "January","February","March","April","May","June","July","August",
                       "September","October","November","December"]
            df_m = filtered_df["Month"].value_counts().reset_index()
            df_m.columns = ["Month", "Count"]
            df_m["Sort_Idx"] = df_m["Month"].apply(lambda x: m_order.index(x) if x in m_order else 99)
            df_m = df_m.sort_values("Sort_Idx")
            fig = px.line(df_m, x="Month", y="Count", markers=True,
                          title="Monthly Periodic Distribution Trend",
                          color_discrete_sequence=["#00c8ff"])
            fig.update_layout(**CHART_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)
    with c4:
        if "Day_of_Week" in filtered_df.columns:
            df_d = filtered_df["Day_of_Week"].value_counts().reset_index()
            df_d.columns = ["Day", "Volume"]
            fig = px.bar(df_d, x="Day", y="Volume",
                         title="Log Frequency Across Weekly Cycles",
                         color="Volume", color_continuous_scale="Teal")
            fig.update_layout(**CHART_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

with tab_deepdive:
    st.markdown('<div class="section-header">🔍 Environmental Matrix Categorizations</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if "Weather_Conditions" in filtered_df.columns:
            df_w = filtered_df["Weather_Conditions"].value_counts().head(7).reset_index()
            df_w.columns = ["Weather", "Total"]
            fig = px.bar(df_w, x="Total", y="Weather", orientation="h",
                         title="Atmospheric Weather Impact Magnitudes",
                         color="Total", color_continuous_scale="Blues")
            fig.update_layout(**CHART_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        if "Road_Surface_Conditions" in filtered_df.columns:
            df_r = filtered_df["Road_Surface_Conditions"].value_counts().head(7).reset_index()
            df_r.columns = ["Surface", "Total"]
            fig = px.bar(df_r, x="Surface", y="Total",
                         title="Road Surface Mechanical Conditions",
                         color="Total", color_continuous_scale="Teal")
            fig.update_layout(**CHART_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        if "Urban_or_Rural_Area" in filtered_df.columns:
            df_u = filtered_df["Urban_or_Rural_Area"].value_counts().reset_index()
            df_u.columns = ["Area", "Total"]
            fig = px.pie(df_u, names="Area", values="Total",
                         title="Geographic Typology Spread Allocation",
                         color_discrete_sequence=["#0055ff", "#00ffcc"])
            fig.update_layout(**CHART_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)
    with c4:
        if "Speed_limit" in filtered_df.columns:
            df_sp = filtered_df["Speed_limit"].value_counts().reset_index()
            df_sp.columns = ["Limit", "Incidents"]
            df_sp["Limit"] = df_sp["Limit"].astype(str) + " mph"
            fig = px.bar(df_sp, x="Limit", y="Incidents",
                         title="Incident Frequency by Regulated Speed Zones",
                         color="Incidents", color_continuous_scale="Plasma")
            fig.update_layout(**CHART_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

with tab_ai:
    st.markdown('<div class="section-header">🤖 Predictive Deep Risk Classification Node</div>', unsafe_allow_html=True)

    MODEL_INPUTS    = ["Weather_Conditions", "Road_Surface_Conditions", "Speed_limit",
                       "Urban_or_Rural_Area", "Light_Conditions", "Vehicle_Type"]
    TARGET_VARIABLE = "Accident_Severity"

    if all(col in df.columns for col in MODEL_INPUTS + [TARGET_VARIABLE]):
        with st.spinner("Optimizing operational weights..."):
            model, encoders, accuracy, feature_names = optimize_and_train_model(
                df, MODEL_INPUTS, TARGET_VARIABLE
            )

        st.metric("Core Engine Test-Set Classification Accuracy", f"{accuracy * 100:.2f}%")

        st.markdown(
            "<div style='margin-top:20px; font-weight:600; color:#ffffff;'>"
            "Live Scenario Risk Simulator Configuration</div>",
            unsafe_allow_html=True
        )
        p1, p2, p3 = st.columns(3)
        with p1:
            ui_weather = st.selectbox(
                "Atmospheric State Select",
                sorted(df["Weather_Conditions"].unique().tolist())
            )
            ui_surface = st.selectbox(
                "Surface Wetness Matrix",
                sorted(df["Road_Surface_Conditions"].unique().tolist())
            )
        with p2:
            ui_speed = st.slider("Velocity Threshold Mapping (mph)", 10, 70, 30, step=10)
            ui_area  = st.selectbox(
                "Demographic Settlement Cluster",
                sorted(df["Urban_or_Rural_Area"].unique().tolist())
            )
        with p3:
            ui_light = st.selectbox(
                "Luminance Conditions Profile",
                sorted(df["Light_Conditions"].unique().tolist()) if "Light_Conditions" in df.columns else ["Unknown"]
            )
            ui_vtype = st.selectbox(
                "Involved Vehicle Category",
                sorted(df["Vehicle_Type"].unique().tolist()) if "Vehicle_Type" in df.columns else ["Unknown"]
            )

        if st.button("Execute Core Machine Inference Validation", use_container_width=True):
            try:
                input_vector = []
                mapping_pairs = [
                    ("Weather_Conditions",    ui_weather),
                    ("Road_Surface_Conditions", ui_surface),
                    ("Speed_limit",            ui_speed),
                    ("Urban_or_Rural_Area",    ui_area),
                    ("Light_Conditions",       ui_light),
                    ("Vehicle_Type",           ui_vtype),
                ]

                for col, val in mapping_pairs:
                    if col in encoders:
                        try:
                            input_vector.append(encoders[col].transform([str(val)])[0])
                        except:
                            input_vector.append(0)
                    else:
                        input_vector.append(float(val))

                pred           = model.predict([input_vector])[0]
                probs          = model.predict_proba([input_vector])[0]
                resolved_label = encoders[TARGET_VARIABLE].inverse_transform([pred])[0]
                alert_c        = {"Fatal": "#ff3333", "Serious": "#ffaa00", "Slight": "#00cc88"}.get(
                    resolved_label, "#00c8ff"
                )

                prob_breakdown = "  •  ".join([
                    f"<span style='color:#ffffff !important;'>"
                    f"{encoders[TARGET_VARIABLE].classes_[idx]}:</span> "
                    f"<span style='color:#00c8ff !important;'>{prob*100:.1f}%</span>"
                    for idx, prob in enumerate(probs)
                ])

                with st.container():
                    st.markdown(f"""
                    <div class="prediction-container-fix"
                         style="background:rgba(4,18,48,0.95);
                                border:2px solid {alert_c};
                                border-radius:12px; padding:25px;
                                text-align:center; margin-top:20px;
                                box-shadow:0 0 20px {alert_c}30;">
                        <div style="font-size:0.95rem; color:#aabbcc !important;
                                    text-transform:uppercase; letter-spacing:1.5px;
                                    font-weight:600; margin-bottom:5px;">
                            Model Simulation Prediction Result
                        </div>
                        <div style="font-size:2.6rem; font-weight:800;
                                    color:{alert_c} !important; margin:10px 0;
                                    text-shadow:0 0 10px {alert_c}40;">
                            {resolved_label} Severity Class
                        </div>
                        <p style="font-size:0.92rem; color:#ffffff !important;
                                  margin-bottom:15px; font-weight:400;">
                            Confidence Breakdown — Classification Matrix Distribution
                        </p>
                        <div style="font-weight:700; color:#00c8ff !important;
                                    font-size:1.15rem; letter-spacing:0.8px;
                                    border-top:1px solid rgba(255,255,255,0.1);
                                    padding-top:15px;">
                            {prob_breakdown}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Inference failure: {str(e)}")
    else:
        st.warning(
            "Prediction engine requires these columns which are missing from your dataset: "
            + ", ".join([c for c in MODEL_INPUTS + [TARGET_VARIABLE] if c not in df.columns])
        )

st.markdown("""
<div style="text-align:center; padding:50px 0 15px 0; color:#aabbcc !important;
            font-size:0.8rem; letter-spacing:0.8px;
            border-top:1px solid rgba(255,255,255,0.05); margin-top:40px;">
    Operational Risk Control Center Platform • Road Accident Analytics Engine
</div>
""", unsafe_allow_html=True)