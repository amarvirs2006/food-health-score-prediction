import streamlit as st
import pandas as pd
import pickle

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Food Health Score Prediction",
    page_icon="🥗",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}

.stButton>button {
    background-color: #16a34a;
    color: white;
    border-radius: 10px;
    height: 50px;
    width: 100%;
    font-size: 18px;
    font-weight: bold;
}

.stButton>button:hover {
    background-color: #15803d;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL & ENCODER ----------------

with open("Models/random_forest.pkl", "rb") as file:
    model = pickle.load(file)

with open("Models/onehot_encoder.pkl", "rb") as file:
    encoder = pickle.load(file)

# ---------------- SIDEBAR ----------------

st.sidebar.title("🍏 Project Info")
st.sidebar.write("**Model:** Random Forest Regressor")
st.sidebar.write("**Dataset:** 40,000 Food Products")
st.sidebar.write("**Target:** Health Score")

st.sidebar.markdown("---")
st.sidebar.write("Made by **Amarvir Singh**")

# ---------------- TITLE ----------------

st.title("🥗 Food Health Score Prediction")
st.write("Predict how healthy a food product is using Machine Learning.")

st.markdown("---")

# ---------------- INPUT SECTION ----------------

st.subheader("📝 Enter Nutritional Information")

col1, col2 = st.columns(2)

with col1:
    serving_size = st.number_input("Serving Size (g)", min_value=0.0, value=100.0)
    calories = st.number_input("Calories", min_value=0.0, value=120.0)
    carbs_g = st.number_input("Carbohydrates (g)", min_value=0.0, value=15.0)
    calcium_mg = st.number_input("Calcium (mg)", min_value=0.0, value=20.0)
    fat_g = st.number_input("Fat (g)", min_value=0.0, value=5.0)
    protein_g = st.number_input("Protein (g)", min_value=0.0, value=8.0)

with col2:
    saturated_fat_g = st.number_input("Saturated Fat (g)", min_value=0.0, value=2.0)
    fiber_g = st.number_input("Fiber (g)", min_value=0.0, value=3.0)
    iron_mg = st.number_input("Iron (mg)", min_value=0.0, value=1.5)
    sodium_mg = st.number_input("Sodium (mg)", min_value=0.0, value=150.0)
    sugar_g = st.number_input("Sugar (g)", min_value=0.0, value=6.0)
    cholesterol_mg = st.number_input("Cholesterol (mg)", min_value=0.0, value=10.0)

food_type = st.selectbox(
    "Food Type",
    [
        "Fruits",
        "Vegetables",
        "Grains",
        "Dairy",
        "Meat & Poultry",
        "Seafood",
        "Beverages",
        "Snacks & Sweets",
        "Other"
    ]
)

st.markdown("---")

# ---------------- PREDICT BUTTON ----------------

predict_button = st.button("🔍 Predict Health Score")

if predict_button:

    # ---------------- CREATE INPUT DATAFRAME ----------------

    input_df = pd.DataFrame({
        "serving_size": [serving_size],
        "calories": [calories],
        "carbs_g": [carbs_g],
        "calcium_mg": [calcium_mg],
        "fat_g": [fat_g],
        "protein_g": [protein_g],
        "saturated_fat_g": [saturated_fat_g],
        "fiber_g": [fiber_g],
        "iron_mg": [iron_mg],
        "sodium_mg": [sodium_mg],
        "sugar_g": [sugar_g],
        "cholesterol_mg": [cholesterol_mg],
        "food_type": [food_type]
    })

    # ---------------- ONE HOT ENCODING ----------------

    encoded = encoder.transform(input_df[["food_type"]])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(["food_type"])
    )

    input_df = input_df.drop("food_type", axis=1)
    input_df = pd.concat([input_df.reset_index(drop=True), encoded_df], axis=1)

    # ---------------- PREDICTION ----------------

    prediction = model.predict(input_df)[0]
    prediction = max(0, min(100, prediction))
    prediction = round(prediction, 2)

    st.markdown("---")

    st.subheader("🎯 Prediction Result")

    st.metric(
        label="Predicted Health Score",
        value=f"{prediction} / 100"
    )

    st.progress(prediction / 100)

    # ---------------- HEALTH STATUS ----------------

    if prediction >= 80:
        st.success("🟢 Healthy Food")
        tip = "Excellent choice! This food has a strong nutritional profile."
    elif prediction >= 60:
        st.warning("🟡 Moderately Healthy")
        tip = "Good choice, but consume in moderation as part of a balanced diet."
    elif prediction >= 40:
        st.warning("🟠 Average Nutritional Value")
        tip = "This food is acceptable occasionally, but healthier alternatives may exist."
    else:
        st.error("🔴 Less Healthy Food")
        tip = "This food may be high in sugar, sodium, or unhealthy fats."

    # ---------------- NUTRITION SUMMARY ----------------

    st.markdown("## 📋 Nutrition Summary")

    summary_df = pd.DataFrame({
        "Nutrient": [
            "Serving Size (g)",
            "Calories",
            "Carbohydrates (g)",
            "Fat (g)",
            "Protein (g)",
            "Fiber (g)",
            "Sugar (g)",
            "Sodium (mg)",
            "Calcium (mg)",
            "Iron (mg)",
            "Saturated Fat (g)",
            "Cholesterol (mg)"
        ],
        "Value": [
            serving_size,
            calories,
            carbs_g,
            fat_g,
            protein_g,
            fiber_g,
            sugar_g,
            sodium_mg,
            calcium_mg,
            iron_mg,
            saturated_fat_g,
            cholesterol_mg
        ]
    })

    st.dataframe(summary_df, use_container_width=True)

    # ---------------- BAR CHART ----------------

    chart_df = pd.DataFrame({
        "Nutrient": [
            "Calories",
            "Carbs",
            "Fat",
            "Protein",
            "Fiber",
            "Sugar"
        ],
        "Value": [
            calories,
            carbs_g,
            fat_g,
            protein_g,
            fiber_g,
            sugar_g
        ]
    })

    st.markdown("## 📊 Nutrition Chart")
    st.bar_chart(chart_df.set_index("Nutrient"))

    # ---------------- HEALTH TIP ----------------

    st.markdown("## 💡 Health Tip")
    st.info(tip)

    # ---------------- FOOTER ----------------

    st.markdown("---")
    st.caption("Developed by Amarvir Singh | Food Health Score Prediction using Machine Learning")