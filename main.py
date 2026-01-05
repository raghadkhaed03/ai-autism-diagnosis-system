import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report
import tkinter as tk
from tkinter import messagebox

# --- Global Yes/No Columns ---
yes_no_columns = ["Eye Contact", "Non-Verbal Cues Response", "Repetitive Behaviors", "Social",
                  "Speech Delay", "Learning disorder", "Genetic Disorders",
                  "Depression", "Intellectual Disability", "Social/Behavioural Issues",
                  "Family_mem_with_ASD", "Anxiety_disorder", "Jaundice"]

# --- Read Data ---
train_data = pd.read_csv(r"C:\Users\halaa\Downloads\data_csv.csv")
test_data = pd.read_csv(r"C:\Users\halaa\Downloads\data_csv.csv")

# --- Preprocessing ---
def preprocess_data(data):
    if "Gender" in data.columns:
        data["Gender"] = data["Gender"].map({"F": 0, "M": 1})

    for col in yes_no_columns + ["ASD_traits"]:
        if col in data.columns:
            data[col] = data[col].map({"No": 0, "Yes": 1})

    # Fill numerical NaN
    num_cols = data.select_dtypes(include=['float64', 'int64']).columns
    data[num_cols] = data[num_cols].fillna(data[num_cols].mean())

    # Fill remaining yes/no NaN with 0
    for col in yes_no_columns:
        if col in data.columns:
            data[col] = data[col].fillna(0)

    return data

train_data = preprocess_data(train_data)
test_data = preprocess_data(test_data)

# --- Align features ---
common_features = [col for col in train_data.columns if col != "ASD_traits"]
common_features = [f for f in common_features if f in test_data.columns]

X_train = train_data[common_features]
y_train = train_data["ASD_traits"]

X_test = test_data[common_features]
y_test = test_data["ASD_traits"]

# --- Standardization ---
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- Train Model ---
model = GaussianNB()
model.fit(X_train, y_train)

# --- Evaluate ---
y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))

# --- GUI Prediction Function ---
def predict():
    try:
        user_input = []
        for i, col in enumerate(common_features):
            if col in yes_no_columns:
                val = dropdown_vars[col].get()
                user_input.append(1 if val == "Yes" else 0)
            elif col == "Gender":
                val = dropdown_vars[col].get()
                user_input.append(1 if val == "M" else 0)
            else:
                val = entries[col].get()
                user_input.append(float(val))

        # Scale and predict
        user_input = scaler.transform([user_input])
        prediction = model.predict(user_input)[0]

        if prediction == 1:
            messagebox.showinfo("Result", "✅ The child may have Autism Spectrum Disorder (ASD).")
        else:
            messagebox.showinfo("Result", "❌ The child is unlikely to have Autism Spectrum Disorder (ASD).")
    except Exception as e:
        messagebox.showerror("Error", str(e))

# --- Build GUI ---
root = tk.Tk()
root.title("Autism Diagnosis System")

entries = {}
dropdown_vars = {}

for i, col in enumerate(common_features):
    tk.Label(root, text=f"{col}").grid(row=i, column=0, padx=5, pady=5, sticky="w")
    if col in yes_no_columns:
        var = tk.StringVar(value="No")
        dropdown = tk.OptionMenu(root, var, "Yes", "No")
        dropdown.grid(row=i, column=1, padx=5, pady=5)
        dropdown_vars[col] = var
    elif col == "Gender":
        var = tk.StringVar(value="F")
        dropdown = tk.OptionMenu(root, var, "F", "M")
        dropdown.grid(row=i, column=1, padx=5, pady=5)
        dropdown_vars[col] = var
    else:
        e = tk.Entry(root)
        e.grid(row=i, column=1, padx=5, pady=5)
        entries[col] = e

tk.Button(root, text="Diagnose", command=predict).grid(row=len(common_features), column=0, columnspan=2, pady=10)

root.mainloop()
