import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

# ============================
# LOAD DATA
# ============================
exercise = pd.read_csv("gym_members_exercise_tracking.csv")
food = pd.read_csv("FOOD-DATA-GROUP3.csv")

# ============================
# CLEAN DATA
# ============================
exercise = exercise[[
    'Age', 'Weight (kg)', 'Height (m)',
    'Session_Duration (hours)',
    'Calories_Burned',
    'Workout_Type'
]].dropna()

food = food[['food', 'Caloric Value']].dropna()

# ============================
# LIMIT TO 4 CLASSES (IMPORTANT)
# ============================
top_classes = exercise['Workout_Type'].value_counts().nlargest(4).index
exercise = exercise[exercise['Workout_Type'].isin(top_classes)]

# ============================
# ADD GOAL FEATURE
# ============================
goals = ['fat_loss', 'muscle_gain', 'maintenance']
exercise['Goal'] = np.random.choice(goals, size=len(exercise))

# ============================
# ENCODING
# ============================
le_workout = LabelEncoder()
le_goal = LabelEncoder()

exercise['Workout_Type'] = le_workout.fit_transform(exercise['Workout_Type'])
exercise['Goal'] = le_goal.fit_transform(exercise['Goal'])

# ============================
# FEATURES & TARGETS
# ============================
X = exercise[['Age','Weight (kg)','Height (m)','Session_Duration (hours)','Goal']]

y_workout = exercise['Workout_Type']
y_calories = exercise['Calories_Burned']

# Macronutrients
y_protein = y_calories * 0.3 / 4
y_carbs = y_calories * 0.4 / 4
y_fat = y_calories * 0.3 / 9

y_macros = np.vstack([y_protein, y_carbs, y_fat]).T

# ============================
# SCALING
# ============================
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ============================
# TRAIN TEST SPLIT
# ============================
X_train, X_test, y_w_train, y_w_test, y_c_train, y_c_test, y_m_train, y_m_test = train_test_split(
    X, y_workout, y_calories, y_macros, test_size=0.2, random_state=42
)

# ============================
# MODEL
# ============================
input_layer = Input(shape=(X.shape[1],))

x = Dense(128, activation='relu')(input_layer)
x = Dense(64, activation='relu')(x)

workout_out = Dense(len(le_workout.classes_), activation='softmax', name='workout')(x)
calorie_out = Dense(1, name='calories')(x)
macro_out = Dense(3, name='macros')(x)

model = Model(inputs=input_layer, outputs=[workout_out, calorie_out, macro_out])

# ============================
# COMPILE
# ============================
model.compile(
    optimizer='adam',
    loss={
        'workout': 'sparse_categorical_crossentropy',
        'calories': 'mse',
        'macros': 'mse'
    },
    metrics={
        'workout': 'accuracy',
        'calories': 'mae'
    }
)

# ============================
# TRAIN
# ============================
history = model.fit(
    X_train,
    {
        'workout': y_w_train,
        'calories': y_c_train,
        'macros': y_m_train
    },
    epochs=25,
    batch_size=16,
    validation_split=0.2
)

# ============================
# ACCURACY GRAPH
# ============================
plt.figure()
plt.plot(history.history['workout_accuracy'], label='Train Accuracy')
plt.plot(history.history['val_workout_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Workout Accuracy vs Epochs')
plt.legend()
plt.show()

# ============================
# EVALUATION
# ============================
results = model.evaluate(
    X_test,
    {
        'workout': y_w_test,
        'calories': y_c_test,
        'macros': y_m_test
    }
)

print("\n===== MODEL PERFORMANCE =====")

workout_accuracy = results[4]
print("Workout Accuracy:", round(workout_accuracy * 100, 2), "%")

# ============================
# CONFUSION MATRIX (4x4)
# ============================
pred_test = model.predict(X_test)
y_pred = np.argmax(pred_test[0], axis=1)

cm = confusion_matrix(y_w_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.title("Confusion Matrix (Workout)")
plt.show()

# ============================
# USER INPUT
# ============================
print("\n===== ENTER YOUR DETAILS =====")

age = int(input("Age: "))
weight = float(input("Weight (kg): "))
height = float(input("Height (m): "))
duration = float(input("Workout duration (hours): "))

goal = input("Goal (fat_loss / muscle_gain / maintenance): ").strip().lower()

valid_goals = ['fat_loss', 'muscle_gain', 'maintenance']
if goal not in valid_goals:
    print("Invalid goal! Please enter correct value.")
    exit()

goal_encoded = le_goal.transform([goal])[0]

user_input = np.array([[age, weight, height, duration, goal_encoded]])
user_input = scaler.transform(user_input)

# ============================
# PREDICTION
# ============================
pred = model.predict(user_input)

workout = np.argmax(pred[0], axis=1)
workout_name = le_workout.inverse_transform(workout)[0]

calories = pred[1][0][0]
protein, carbs, fat = pred[2][0]

# ============================
# ADAPTIVE LOGIC
# ============================
if goal == "fat_loss":
    calories *= 0.8
elif goal == "muscle_gain":
    calories *= 1.2

# ============================
# FOOD RECOMMENDATION
# ============================
if goal == "fat_loss":
    food_filtered = food[food['Caloric Value'] < 400]
elif goal == "muscle_gain":
    food_filtered = food[food['Caloric Value'] > 300]
else:
    food_filtered = food

food_filtered['diff'] = abs(food_filtered['Caloric Value'] - calories)
recommended_foods = food_filtered.sort_values('diff').head(5)

# ============================
# OUTPUT
# ============================
print("\n===== YOUR FITNESS PLAN =====")

print("\nWorkout Recommendation:", workout_name)
print("Estimated Calories:", round(calories, 2))

print("\nMacronutrients:")
print("Protein:", round(protein, 2), "g")
print("Carbs:", round(carbs, 2), "g")
print("Fat:", round(fat, 2), "g")

print("\nRecommended Foods:")
print(recommended_foods[['food', 'Caloric Value']])

print("\n===== SYSTEM INSIGHT =====")
print("This system uses deep learning to generate personalized fitness and diet recommendations.")