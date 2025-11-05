# ===============================
# WEATHER FORECASTING USING HMM
# ===============================
# Description:
# This project predicts weather patterns using Hidden Markov Models (HMM)
# on hourly historical weather data. It learns transition probabilities between
# hidden states (like sunny, cloudy, rainy) based on features such as temperature,
# humidity, precipitation, and cloud cover.

import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Step 1: Load and preprocess data
# -----------------------------
data = pd.read_csv("jaipur_selected.csv")  # Replace with your dataset path
data['date_time'] = pd.to_datetime(data['date_time'])
data = data.sort_values('date_time')

# Select important numeric features
features = data[['tempC', 'humidity', 'precipMM', 'cloudcover']].ffill().values

# -----------------------------
# Step 2: Normalize features
# -----------------------------
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# -----------------------------
# Step 3: Train Gaussian HMM
# -----------------------------
n_states = 3  # Try 3 or 4 for experiments
model = hmm.GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=300, random_state=42)
model.fit(features_scaled)

# -----------------------------
# Step 4: Predict hidden states
# -----------------------------
hidden_states = model.predict(features_scaled)
data['hidden_state'] = hidden_states

# -----------------------------
# Step 5: Emission Matrix (means)
# -----------------------------
emission_means = pd.DataFrame(model.means_, columns=['tempC', 'humidity', 'precipMM', 'cloudcover'])

# -----------------------------
# Step 6: Transition Matrix
# -----------------------------
transition_matrix = pd.DataFrame(model.transmat_,
                                 columns=[f"State {i}" for i in range(n_states)],
                                 index=[f"State {i}" for i in range(n_states)])

# -----------------------------
# Step 7: Label states manually based on feature averages
# -----------------------------
state_labels = {}
for i, row in emission_means.iterrows():
    if row['humidity'] < 0 and row['cloudcover'] < 0:
        state_labels[i] = "Sunny"
    elif row['humidity'] > 0 and row['cloudcover'] > 0 and row['precipMM'] < 1:
        state_labels[i] = "Cloudy"
    else:
        state_labels[i] = "Rainy"

data['weather_label'] = data['hidden_state'].map(state_labels)

# ==============================
# ORGANISED CONSOLE OUTPUT
# ==============================
print("\n" + "="*60)
print("🌦 WEATHER FORECASTING USING HIDDEN MARKOV MODEL")
print("="*60)

# Emission Means
print("\n📈 Emission Means (Average Observation per Hidden State):")
print(emission_means.to_string(index=True))

# Emission Covariances
print("\n📉 Emission Covariances (Feature Variability per State):")
for i, cov in enumerate(model.covars_):
    print(f"\nState {i}:")
    cov_df = pd.DataFrame(
        cov,
        columns=['tempC', 'humidity', 'precipMM', 'cloudcover'],
        index=['tempC', 'humidity', 'precipMM', 'cloudcover']
    ).round(4)
    print(cov_df)

# Transition Matrix
print("\n🔁 Transition Matrix (Weather State Changes):")
print(transition_matrix.round(4))

# Label States
print("\n☀️ State Labels:")
for k, v in state_labels.items():
    print(f"  • State {k} → {v}")

# -----------------------------
# Step 8: Visualization
# -----------------------------
plt.figure(figsize=(15, 5))
plt.plot(data['date_time'], data['hidden_state'], color='tab:blue', lw=1)
plt.title("Hourly Hidden Weather States (HMM)")
plt.xlabel("Time")
plt.ylabel("Hidden State (0,1,2)")
plt.grid(True)
plt.show()

plt.figure(figsize=(6, 4))
sns.heatmap(model.transmat_, annot=True, cmap='coolwarm', fmt=".2f",
            xticklabels=[state_labels[i] for i in range(n_states)],
            yticklabels=[state_labels[i] for i in range(n_states)])
plt.title("Transition Matrix of Hidden Weather States")
plt.xlabel("Next State")
plt.ylabel("Current State")
plt.show()

plt.figure(figsize=(8, 5))
emission_means.T.plot(kind='bar')
plt.title("Emission Means per Hidden Weather State")
plt.ylabel("Scaled Feature Value")
plt.xlabel("Weather Features")
plt.legend([f"State {i} ({state_labels[i]})" for i in range(n_states)])
plt.grid(True)
plt.show()

# -----------------------------
# Step 9: Save results
# -----------------------------
data.to_csv("hourly_weather_states_output.csv", index=False)

# -----------------------------
# Step 10: Predict next weather state
# -----------------------------
last_state = hidden_states[-1]
next_state = np.argmax(model.transmat_[last_state])

print("\n🔮 Prediction Result:")
print(f"✅ Predicted Next Weather State: {state_labels[next_state]}")
print(f"📊 Next State Probabilities: {np.round(model.transmat_[last_state], 4).tolist()}")

print("="*60)
