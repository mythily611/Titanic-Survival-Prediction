
import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Custom Light Blue Theme
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eaf6ff, #d5edff);
}

.main .block-container {
    padding-top: 2rem;
    max-width: 850px;
}

h1 {
    color: #164e80 !important;
    text-align: center;
    font-weight: 800;
}

h2, h3, p, label {
    color: #244967 !important;
}

div[data-testid="stMetric"] {
    background: #ffffff;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #b9ddf5;
    text-align: center;
}

div.stButton > button {
    background: #2388c9;
    color: white;
    border-radius: 10px;
    border: none;
    width: 100%;
    font-weight: bold;
    padding: 12px;
}

div.stButton > button:hover {
    background: #12649c;
    color: white;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Prediction")

st.markdown(
    "<p style='text-align:center;'>Explore passenger details and predict survival probability.</p>",
    unsafe_allow_html=True
)

st.divider()

st.subheader("👤 Passenger Information")

pclass = st.selectbox("🎟️ Ticket Class", [1, 2, 3])

sex = st.radio("⚧ Sex", ["Female", "Male"], horizontal=True)

age = st.slider("🎂 Passenger Age", 1, 80, 30)

fare = st.slider("💰 Ticket Fare", 0, 500, 30)

st.divider()

if st.button("🔍 Predict Survival"):
    try:
        model = load_model()

        row = pd.DataFrame(
            [[pclass, 1 if sex == "Female" else 0, age, fare]],
            columns=FEATURES
        )

        probability = model.predict_proba(row)[0][1]

        st.success("Prediction completed successfully!")

        st.metric(
            "Estimated Chance of Survival",
            f"{probability:.1%}"
        )

        st.progress(float(probability))

        st.caption(
            "This is an educational prediction based on a historical "
            "Titanic dataset. It is not a guaranteed outcome."
        )

    except FileNotFoundError:
        st.error("Model file is missing. Please add model.joblib.")

    except Exception:
        st.error("Unable to make a prediction. Please try again.")

st.divider()

st.caption("Developed using Python, Scikit-learn and Streamlit.")

