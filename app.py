import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Laptop Price AI",
    page_icon="💻",
    layout="wide"
)

# ---------------- LOAD MODEL AND DATA ----------------

@st.cache_resource
def load_model():
    return joblib.load("laptop_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("dataset/laptops_cleaned.csv")

model = load_model()
df = load_data()

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080d1a, #101c35);
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background: #101a2e;
    border-right: 1px solid #263650;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #eaf2ff;
}

p, label, .stMarkdown {
    color: #cbd5e1;
}

.hero {
    background: linear-gradient(120deg, #142d55, #174b83);
    padding: 35px;
    border-radius: 18px;
    border: 1px solid #32639b;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #dbeafe;
    font-size: 16px;
}

.info-card {
    background: #15243b;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #2b405e;
    text-align: center;
    min-height: 115px;
}

.info-card h2 {
    color: #60a5fa;
    font-size: 28px;
    margin: 5px;
}

.info-card p {
    color: #cbd5e1;
    margin: 0;
}

.result-box {
    background: linear-gradient(120deg, #123c5c, #155e75);
    padding: 35px;
    border-radius: 18px;
    text-align: center;
    border: 1px solid #38bdf8;
    margin-top: 25px;
}

.result-box h3 {
    color: #dbeafe;
}

.price {
    color: #ffffff;
    font-size: 46px;
    font-weight: bold;
    margin: 12px;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #0ea5e9);
    color: white;
    border: none;
    border-radius: 10px;
    height: 52px;
    width: 100%;
    font-size: 17px;
    font-weight: bold;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #0284c7);
    color: white;
    border: none;
}

div[data-baseweb="select"] > div {
    background-color: #17263d;
    border-color: #334b6b;
}

hr {
    border-color: #2b405e;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.markdown("# 💻 Laptop AI")
st.sidebar.caption("MACHINE LEARNING PROJECT")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    ["🏠 Dashboard", "💰 Price Predictor", "ℹ️ About Project"]
)

st.sidebar.divider()

st.sidebar.markdown("### 🤖 Model Details")
st.sidebar.write("**Algorithm:** Random Forest")
st.sidebar.write(f"**Dataset Records:** {len(df)}")
st.sidebar.write(f"**Features:** {len(df.columns) - 1}")

st.sidebar.divider()
st.sidebar.caption("Developed using Python & Machine Learning")

# ---------------- DASHBOARD PAGE ----------------

if page == "🏠 Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>💻 Laptop Price Prediction</h1>
        <p>
        Welcome to Laptop AI Predictor. Estimate laptop prices
        using Machine Learning and hardware specifications.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📊 Project Overview")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="info-card">
            <p>Dataset Records</p>
            <h2>{len(df)}</h2>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <p>Machine Learning Algorithm</p>
            <h2>Random Forest</h2>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="info-card">
            <p>Previous Test R² Score</p>
            <h2>90.1%</h2>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.subheader("🚀 What Can This Project Do?")

    col1, col2 = st.columns(2)

    with col1:
        st.info("📌 Predict estimated laptop prices from selected specifications.")
        st.info("📌 Analyze important laptop features such as RAM and storage.")

    with col2:
        st.info("📌 Use a trained Random Forest Regression model.")
        st.info("📌 Provide quick price estimates through a simple interface.")

    st.write("")
    st.success("Go to Price Predictor from the sidebar to estimate a laptop price.")

# ---------------- PRICE PREDICTOR PAGE ----------------

elif page == "💰 Price Predictor":

    st.markdown("""
    <div class="hero">
        <h1>💰 Laptop Price Estimator</h1>
        <p>Select laptop specifications below to get an estimated price.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("⚙️ Laptop Specifications")
    st.caption("Choose the specifications of the laptop you want to evaluate.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            brand = st.selectbox(
                "🏷️ Laptop Brand",
                sorted(df["brand"].dropna().unique())
            )

            processor = st.selectbox(
                "⚡ Processor",
                sorted(df["cpu_brand"].dropna().unique())
            )

            ram = st.selectbox(
                "🧠 RAM (GB)",
                sorted(df["ram_gb"].dropna().unique())
            )

            storage = st.selectbox(
                "💾 Storage (GB)",
                sorted(df["storage_gb"].dropna().unique())
            )

        with col2:

            gpu = st.selectbox(
                "🎮 GPU Brand",
                sorted(df["gpu_brand"].dropna().unique())
            )

            os_name = st.selectbox(
                "🖥️ Operating System",
                sorted(df["os_name"].dropna().unique())
            )

            display = st.selectbox(
                "📺 Display Size (Inches)",
                sorted(df["display_size_inch"].dropna().unique())
            )

        st.write("")

        predict_button = st.form_submit_button(
            "🚀 Predict Laptop Price"
        )

    if predict_button:

        input_data = pd.DataFrame([{
            col: (
                df[col].median()
                if pd.api.types.is_numeric_dtype(df[col])
                else df[col].mode()[0]
            )
            for col in df.drop(columns=["price"]).columns
        }])

        # Apply selected specifications

        input_data["brand"] = brand
        input_data["cpu_brand"] = processor
        input_data["ram_gb"] = ram
        input_data["storage_gb"] = storage
        input_data["gpu_brand"] = gpu
        input_data["os_name"] = os_name
        input_data["display_size_inch"] = display

        # Predict price

        predicted_price = model.predict(input_data)[0]

        st.markdown(f"""
        <div class="result-box">
            <h3>✨ Estimated Laptop Price</h3>
            <div class="price">₹{predicted_price:,.0f}</div>
            <p>Prediction generated successfully using Machine Learning</p>
        </div>
        """, unsafe_allow_html=True)

        st.success("Your laptop price has been predicted successfully!")

        st.warning(
            "Note: This is an estimated price. Actual market prices may vary."
        )

# ---------------- ABOUT PROJECT PAGE ----------------

elif page == "ℹ️ About Project":

    st.markdown("""
    <div class="hero">
        <h1>ℹ️ About Our Project</h1>
        <p>Laptop Price Prediction Using Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("🎯 Project Objective")

    st.write("""
    The main objective of this project is to estimate laptop prices
    based on hardware specifications using Machine Learning.

    The system uses a trained Random Forest Regression model
    to generate price predictions.
    """)

    st.divider()

    st.subheader("🛠️ Technologies Used")

    col1, col2 = st.columns(2)

    with col1:
        st.info("🐍 Python")
        st.info("📊 Pandas")
        st.info("🔢 NumPy")

    with col2:
        st.info("🤖 Scikit-learn")
        st.info("📈 Matplotlib")
        st.info("🌐 Streamlit")

    st.divider()

    st.subheader("🤖 Model Performance")

    c1, c2 = st.columns(2)

    with c1:
        st.metric("R² Score", "90.1%")

    with c2:
        st.metric("Mean Absolute Error", "₹14,063.88")

    st.caption(
        "These are the previously obtained test results, "
        "not a guarantee of future prediction accuracy."
    )

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>💻 Laptop AI Predictor | Built with Python & Machine Learning</center>",
    unsafe_allow_html=True
)