# 🚨 Road Accident Risk Analysis Dashboard v2

Final Year Project — AI-Powered Road Safety Analytics

---

## 🚀 Quick Start (VS Code)

### Step 1 — Place these files in your project folder:
```
road_dashboard/
├── app.py
├── train_model.py
├── requirements.txt
└── Road_Accident_Data.csv
```

### Step 2 — Open VS Code terminal (Ctrl + `)

### Step 3 — Create & activate virtual environment
```bash
py -m venv venv
venv\Scripts\activate
```

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 5 — (Optional but recommended) Pre-train the model
```bash
py train_model.py
```
This saves `model.pkl`, `encoders.pkl`, `feature_cols.pkl` — makes app load instantly.

### Step 6 — Run the dashboard
```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser ✅

---

## ⚡ Performance Tips

- Run `train_model.py` once → app loads instantly every time after that
- Without pre-training, model trains in ~10 seconds on first visit to Prediction page
- `st.cache_data` + `st.cache_resource` prevent reloading on every interaction

---

## 📊 Features

| Page | Contents |
|---|---|
| 🏠 Home | KPI cards, quick charts, upload prompt |
| 📊 Data Analysis | Dataset overview, weather, road/vehicle, map, insights |
| 🤖 Prediction | ML model, feature importance, live severity predictor |
| ℹ️ About | Project info, tech stack, ML details |
