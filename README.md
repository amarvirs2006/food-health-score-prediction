# 🥗 Food Health Score Prediction

A Machine Learning project that predicts the **health score of a food product** based on its nutritional information. The project uses a **Random Forest Regressor** model trained on a food nutrition dataset and provides an interactive **Streamlit** web application for real-time predictions.

---

## 📌 Features

- Predicts food health score (0–100)
- Data preprocessing and cleaning
- Missing value handling using KNN Imputer
- One-Hot Encoding for categorical features
- Random Forest Regression model
- Interactive Streamlit web application
- Nutrition summary table
- Nutrition bar chart
- Health status classification
- Personalized health tips

---

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Pickle

---

## 📂 Project Structure

```
Food-Health-Score-Prediction/
│
├── Dataset/
│   ├── foods.csv
│   └── processed_foods.csv
│
├── Models/
│   ├── random_forest.pkl
│   ├── onehot_encoder.pkl
│   └── knn_imputer.pkl
│
├── dataset_preprocessing.py
├── model_training.py
├── app.py
└── README.md
```

---

## ⚙️ Machine Learning Workflow

1. Load the food nutrition dataset
2. Remove unnecessary columns
3. Handle missing values using KNN Imputer
4. Encode categorical features using One-Hot Encoding
5. Split the dataset into training and testing sets
6. Train a Random Forest Regression model
7. Evaluate the model using R² Score
8. Save the trained model and preprocessing objects
9. Predict food health scores through the Streamlit application

---

## 📊 Model

- **Algorithm:** Random Forest Regressor
- **Preprocessing:** KNN Imputer + One-Hot Encoding
- **Evaluation Metric:** R² Score

---

## 🎯 Inputs

The application accepts the following nutritional values:

- Serving Size
- Calories
- Carbohydrates
- Fat
- Protein
- Saturated Fat
- Fiber
- Sugar
- Sodium
- Calcium
- Iron
- Cholesterol
- Food Type

---

## 📈 Output

The model predicts:

- Health Score (0–100)
- Health Status
- Nutrition Summary
- Nutrition Chart
- Health Recommendation



## 👨‍💻 Author

**Amarvir Singh**

---