# ============================================
# STREAMLIT UI - FITNESS AI SYSTEM
# ============================================

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense


@st.cache_data
def load_data():
    exercise = pd.read_csv("gym_members_exercise_tracking.csv")
    food = pd.read_csv("FOOD-DATA-GROUP3.csv")
    return exercise, food

exercise, food = load_data()


@st.cache_resource
def train_model():

    data = exercise[[
        'Age', 'Weight (kg)', 'Height (m)',
        'Session_Duration (hours)',
        'Calories_Burned',
        'Workout_Type'
    ]].dropna()

    goals = ['fat_loss', 'muscle_gain', 'maintenance']
    data['Goal'] = np.random.choice(goals, size=len(data))

    le_workout = LabelEncoder()
    le_goal = LabelEncoder()

    data['Workout_Type'] = le_workout.fit_transform(data['Workout_Type'])
    data['Goal'] = le_goal.fit_transform(data['Goal'])

    X = data[['Age','Weight (kg)','Height (m)','Session_Duration (hours)','Goal']]
    y_workout = data['Workout_Type']
    y_calories = data['Calories_Burned']

    # Macros
    y_protein = y_calories * 0.3 / 4
    y_carbs = y_calories * 0.4 / 4
    y_fat = y_calories * 0.3 / 9
    y_macros = np.vstack([y_protein, y_carbs, y_fat]).T

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_w_train, y_w_test, y_c_train, y_c_test, y_m_train, y_m_test = train_test_split(
        X, y_workout, y_calories, y_macros, test_size=0.2
    )

    input_layer = Input(shape=(X.shape[1],))
    x = Dense(128, activation='relu')(input_layer)
    x = Dense(64, activation='relu')(x)

    workout_out = Dense(len(le_workout.classes_), activation='softmax')(x)
    calorie_out = Dense(1)(x)
    macro_out = Dense(3)(x)

    model = Model(inputs=input_layer, outputs=[workout_out, calorie_out, macro_out])

    model.compile(
        optimizer='adam',
        loss=['sparse_categorical_crossentropy', 'mse', 'mse']
    )

    model.fit(X_train, [y_w_train, y_c_train, y_m_train], epochs=10, batch_size=16)

    return model, scaler, le_workout, le_goal

model, scaler, le_workout, le_goal = train_model()

# ============================================
# UI DESIGN
# ============================================
st.title("🏋️ AI Fitness & Diet Recommendation System")
st.write("Get personalized workout & diet plan using Deep Learning")

# User inputs
age = st.slider("Age", 15, 60, 25)
weight = st.number_input("Weight (kg)", 40.0, 120.0, 70.0)
height = st.number_input("Height (m)", 1.4, 2.1, 1.75)
duration = st.slider("Workout Duration (hours)", 0.5, 3.0, 1.0)

goal = st.selectbox("Goal", ["fat_loss", "muscle_gain", "maintenance"])

# ============================================
# PREDICTION BUTTON
# ============================================
if st.button("Generate Plan"):

    goal_encoded = le_goal.transform([goal])[0]

    user_input = np.array([[age, weight, height, duration, goal_encoded]])
    user_input = scaler.transform(user_input)

    pred = model.predict(user_input)

    workout = np.argmax(pred[0], axis=1)
    workout_name = le_workout.inverse_transform(workout)[0]

    calories = pred[1][0][0]
    protein, carbs, fat = pred[2][0]

    # Adaptive logic
    if goal == "fat_loss":
        calories *= 0.8
    elif goal == "muscle_gain":
        calories *= 1.2

    # Food filtering
    food_clean = food[['food','Caloric Value']].dropna()

    if goal == "fat_loss":
        food_clean = food_clean[food_clean['Caloric Value'] < 400]
    elif goal == "muscle_gain":
        food_clean = food_clean[food_clean['Caloric Value'] > 300]

    food_clean['diff'] = abs(food_clean['Caloric Value'] - calories)
    recommended = food_clean.sort_values('diff').head(5)

    # ============================================
    # OUTPUT DISPLAY
    # ============================================
    st.subheader("🏋️ Workout Recommendation")
    st.success(workout_name)

    st.subheader("🔥 Daily Calories")
    st.info(f"{round(calories, 2)} kcal")

    st.subheader("🥗 Macronutrients")
    st.write(f"Protein: {round(protein,2)} g")
    st.write(f"Carbs: {round(carbs,2)} g")
    st.write(f"Fat: {round(fat,2)} g")

    st.subheader("🍽️ Recommended Foods")
    st.dataframe(recommended[['food','Caloric Value']])

    st.caption("AI-powered personalized fitness system using Deep Learning")