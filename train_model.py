"""
train_model.py
Run this ONCE to train and save the model:
    python train_model.py

It reads Road_Accident_Data.csv and saves:
    model.pkl        — trained RandomForestClassifier
    encoders.pkl     — LabelEncoders for each feature
    label_enc.pkl    — LabelEncoder for target (Accident_Severity)
    feature_cols.pkl — list of feature column names
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

print("📂 Loading dataset...")
df = pd.read_csv("Road_Accident_Data.csv")
print(f"   Loaded {len(df):,} rows")

# ── Features & Target
FEATURES = [
    "Weather_Conditions",
    "Road_Surface_Conditions",
    "Speed_limit",
    "Vehicle_Type",
    "Light_Conditions",
    "Urban_or_Rural_Area",
    "Road_Type",
    "Number_of_Vehicles",
    "Day_of_Week",
]
TARGET = "Accident_Severity"

available = [c for c in FEATURES if c in df.columns]
ml_df = df[available + [TARGET]].dropna()

# ── Balanced sampling
print("⚖️  Balancing classes...")
groups = []
min_count = ml_df[TARGET].value_counts().min()
sample_per_class = min(min_count, 6000)
for sev, grp in ml_df.groupby(TARGET):
    groups.append(grp.sample(sample_per_class, random_state=42))
ml_df = pd.concat(groups).sample(frac=1, random_state=42)
print(f"   Balanced dataset: {len(ml_df):,} rows ({sample_per_class:,} per class)")

# ── Encode
print("🔢 Encoding features...")
le_dict = {}
ml_enc = ml_df.copy()
for col in ml_enc.select_dtypes(include="object").columns:
    le = LabelEncoder()
    ml_enc[col] = le.fit_transform(ml_enc[col].astype(str))
    le_dict[col] = le

X = ml_enc[available]
y = ml_enc[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# ── Train
print("🌳 Training RandomForestClassifier...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced",
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {acc*100:.1f}%")
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=le_dict[TARGET].classes_))

# ── Save
print("\n💾 Saving model files...")
with open("model.pkl",        "wb") as f: pickle.dump(model,    f)
with open("encoders.pkl",     "wb") as f: pickle.dump(le_dict,  f)
with open("feature_cols.pkl", "wb") as f: pickle.dump(available, f)
print("   ✅ model.pkl")
print("   ✅ encoders.pkl")
print("   ✅ feature_cols.pkl")
print("\n🚀 Done! Run: streamlit run app.py")
