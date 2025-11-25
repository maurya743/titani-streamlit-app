import streamlit as st
import pandas as pd
import joblib

# Load model and feature metadata
model = joblib.load("titanic_logreg.pkl")
feature_cols = joblib.load("feature_cols.pkl")

st.title("Titanic Survival Prediction App")
st.write("Enter passenger details to predict survival using a trained Logistic Regression model.")

# --- User inputs (match your original features) ---

pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 0, 80, 30)
sibsp = st.number_input("Siblings / Spouses aboard (SibSp)", min_value=0, max_value=10, value=0)
parch = st.number_input("Parents / Children aboard (Parch)", min_value=0, max_value=10, value=0)
fare = st.slider("Fare", 0.0, 600.0, 30.0)
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])
title = st.selectbox("Title", ["Mr", "Mrs", "Miss", "Master", "Rare"])

# Engineered features
family_size = sibsp + parch + 1
is_alone = 1 if family_size == 1 else 0

# --- Manual encoding exactly like in your notebook ---

# Sex: assume 1 = female, 0 = male
sex_num = 1 if sex == "female" else 0

# Embarked dummies: Embarked_Q, Embarked_S (C is baseline)
embarked_q = 1 if embarked == "Q" else 0
embarked_s = 1 if embarked == "S" else 0

# Pclass dummies: Pclass_2.0, Pclass_3.0 (1 is baseline)
pclass_2 = 1 if pclass == 2 else 0
pclass_3 = 1 if pclass == 3 else 0

# Title dummies: Title_Mr, Title_Miss, Title_Mrs, Title_Rare (adjust to your notebook if needed)
title_mr = 1 if title == "Mr" else 0
title_miss = 1 if title == "Miss" else 0
title_mrs = 1 if title == "Mrs" else 0
title_rare = 1 if title in ["Master", "Rare"] else 0  # or however you grouped them

# --- Build input row dict with all features your model expects ---

input_dict = {
    "Sex": sex_num,
    "Age": age,
    "SibSp": sibsp,
    "Parch": parch,
    "Fare": fare,
    "FamilySize": family_size,
    "IsAlone": is_alone,
    "Embarked_Q": embarked_q,
    "Embarked_S": embarked_s,
    "Title_Miss": title_miss,
    "Title_Mr": title_mr,
    "Title_Mrs": title_mrs,
    "Title_Rare": title_rare,
    "Pclass_2.0": pclass_2,
    "Pclass_3.0": pclass_3,
}

# Align columns to training order and add any missing ones with 0
X_input = pd.DataFrame([input_dict])
for col in feature_cols:
    if col not in X_input.columns:
        X_input[col] = 0
X_input = X_input[feature_cols]

# --- Prediction ---

if st.button("Predict Survival"):
    proba = model.predict_proba(X_input)[0, 1]
    pred = model.predict(X_input)[0]

    st.write(f"Survival probability: {proba:.2f}")
    if pred == 1:
        st.success("Predicted outcome: SURVIVED")
    else:
        st.error("Predicted outcome: DID NOT SURVIVE")
