import fastf1
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
import matplotlib.pyplot as plt


# 0. Setup FastF1 cache

fastf1.Cache.enable_cache(r'C:\Users\Gabi\PycharmProjects\F1\f1_cache')
# Activeaza cache-ul local pentru FastF1, ca sa nu descarce de fiecare data aceleasi date


# 1. Incarcare date istorice (train)

year_train = [2024, 2025]  # ani pentru date istorice
train_rows = []  # lista temporara pentru a construi DataFrame-ul

for y in year_train:
    schedule = fastf1.get_event_schedule(y)  # preia calendarul sezonului
    for _, event in schedule.iterrows(): # se parcurge fiecare rand din schedule (fiecare cursa)
        try:
            session = fastf1.get_session(y, event['EventName'], 'R')  # sesiunea de cursa
            session.load()  # incarca datele cursei
            results = session.results  # rezultate finale
            race_date = session.date  # data cursei
            for _, row in results.iterrows(): # pentru fiecare pilot din results se creeaza un dictionar cu informatii
                train_rows.append({
                    "driver": row["Abbreviation"],  # cod pilot
                    "grid": row.get("GridPosition", np.nan),  # pozitia din grila
                    "finish_position": row.get("Position", np.nan),  # pozitia finala
                    "points": row.get("Points", np.nan),  # puncte castigate
                    "status": row.get("Status", "Unknown"),  # DNF sau finish normal
                    "date": race_date  # data cursei
                })
        except Exception as e:
            print(f"Nu am putut incarca date pentru {event['EventName']} {y}: {e}")

# Construim DataFrame-ul final si eliminam duplicatele
train = pd.DataFrame(train_rows).drop_duplicates()

numeric_cols = ["grid", "finish_position", "points"]
# coloanele care trebuie sa fie numerice

for col in numeric_cols:
    train[col] = pd.to_numeric(train[col], errors="coerce")
    # convertim la numeric, erorile devin NaN

train[numeric_cols] = train[numeric_cols].fillna(train[numeric_cols].median())
# inlocuim NaN cu mediana coloanei

train['status'] = train['status'].fillna('Unknown')  # status necunoscut devine 'Unknown'

train = train.sort_values('date', ascending=False)
# sortam descrescator dupa data (ultimele curse primele)

# 2. Feature engineering

train["top10"] = (train["finish_position"] <= 10).astype(int)
# target: 1 daca pilotul termina in Top10, altfel 0

# calculam statistici pentru ultimele 5 curse
train['last5_points'] = train.groupby('driver')['points'].transform(
    lambda x: x.rolling(5, min_periods=1).sum().fillna(0) / 125.0
)
# suma punctelor din ultimele 5 curse, normalizata la 125

train['last5_avg_finish'] = train.groupby('driver')['finish_position'].transform(
    lambda x: x.rolling(5, min_periods=1).mean().fillna(train['finish_position'].median())
)
# media pozitiei finale ultimele 5 curse

train['last5_avg_grid'] = train.groupby('driver')['grid'].transform(
    lambda x: x.rolling(5, min_periods=1).mean().fillna(train['grid'].median())
)
# media pozitiei din grila ultimele 5 curse

train['dnfs_count_last5'] = train.groupby('driver')['status'].transform(
    lambda x: (x == 'DNF').rolling(5, min_periods=1).sum().fillna(0)
)
# cate DNF-uri in ultimele 5 curse

# Delta ultimele 2 curse la finish
train['delta_last2_avg_finish'] = train.groupby('driver')['finish_position'].transform(
    lambda x: x.rolling(2, min_periods=1).apply(lambda r: r.iloc[-1] - r.iloc[0])
)
# imbunatatire/scadere fata de cursa anterioara

# lista finala de features pentru model
features = ["grid", "last5_points", "last5_avg_finish", "last5_avg_grid",
            "dnfs_count_last5", "delta_last2_avg_finish"]

train[features] = train[features].fillna(train[features].median())  # completam eventuale NaN
train = train.dropna(subset=features)  # eliminam randurile fara features

# 3. Antrenare LogisticRegression

X = train[features]  # datele de input
y = train["top10"]   # target-ul

# impartire train/validare
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# pipeline: scale + logistic regression
pipe = Pipeline([
    ('scaler', StandardScaler()),
    # normalizeaza datele
    ('clf', LogisticRegression(max_iter=200))
    # modelul de clasificare
])
pipe.fit(X_train, y_train)  # antrenare

# predictii pe setul de validare
proba = pipe.predict_proba(X_val)[:, 1]
# probabilitatea clasei pozitive (Top10)
y_pred = (proba >= 0.5).astype(int)  # transformare in 0/1

# evaluare
print("Validation AUC:", roc_auc_score(y_val, proba))
print("Validation Accuracy:", accuracy_score(y_val, y_pred))

# 4. Pregatire date target (Baku 2025)

starting_grid = [
    {"driver": "VER", "grid": 1}, {"driver": "SAI", "grid": 2},
    {"driver": "LAW", "grid": 3}, {"driver": "ANT", "grid": 4},
    {"driver": "RUS", "grid": 5}, {"driver": "TSU", "grid": 6},
    {"driver": "NOR", "grid": 7}, {"driver": "HAD", "grid": 8},
    {"driver": "PIA", "grid": 9}, {"driver": "LEC", "grid": 10},
    {"driver": "ALO", "grid": 11}, {"driver": "HAM", "grid": 12},
    {"driver": "BOR", "grid": 13}, {"driver": "STR", "grid": 14},
    {"driver": "BEA", "grid": 15}, {"driver": "COL", "grid": 16},
    {"driver": "HUL", "grid": 17}, {"driver": "GAS", "grid": 18},
    {"driver": "ALB", "grid": 19}, {"driver": "OCO", "grid": 20}
]
target = pd.DataFrame(starting_grid)  # DataFrame pentru grila cursei viitoare

# adaugam features pentru fiecare pilot pe baza ultimelor 5 curse
for driver in target['driver']:
    driver_data = train[train['driver'] == driver].sort_values('date', ascending=False).head(5)
    if not driver_data.empty:
        target.loc[target['driver'] == driver, 'last5_points'] = driver_data['last5_points'].sum() # se face suma punctelor acumulate in ultimele 5 curse
        target.loc[target['driver'] == driver, 'last5_avg_finish'] = driver_data['last5_avg_finish'].mean() # se face media pozitiilor de finish in ultimele 5 curse
        target.loc[target['driver'] == driver, 'last5_avg_grid'] = driver_data['last5_avg_grid'].mean() # se face media pozitiilor din grila in ultimele 5 curse
        target.loc[target['driver'] == driver, 'dnfs_count_last5'] = driver_data['dnfs_count_last5'].sum() # se calculeaza suma dnf-urilor din ultimele 5 curse
        target.loc[target['driver'] == driver, 'delta_last2_avg_finish'] = driver_data['delta_last2_avg_finish'].iloc[-1] # se copiaza diferenta de finish intre ultimele 2 curse ale pilotului
    else:
        # daca nu exista date istorice, completam cu mediana globalului
        target.loc[target['driver'] == driver, features] = train[features].median().values

# predictii
Xt = target[features]
target['proba_top10'] = pipe.predict_proba(Xt)[:, 1]

# salvare CSV
target[['driver', 'grid', 'proba_top10']].to_csv('f1_baku_2025_predictions_final.csv', index=False)

# 5. Vizualizare predictii

plt.figure(figsize=(12, 6))
target.sort_values('proba_top10', ascending=False, inplace=True)
plt.bar(target['driver'], target['proba_top10'], color='green')
plt.xticks(rotation=90)
plt.title('Probabilitate Top 10 – Baku 2025')
plt.ylabel('Probabilitate')
plt.xlabel('Pilot')
plt.tight_layout()
plt.show()

# 6. LLM – generare explicatii

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-small"

def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)  # tokenizer
    mdl = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)  # model
    return tok, mdl

tok, mdl = load_model()  # incarcare model global

def explain_prediction(features: dict, max_new_tokens: int = 120) -> str:
    prompt = (
        "Explain in 3-5 concise sentences why the driver is likely to finish in points (Top10), "
        "using only the provided features without inventing facts.\n"
        f"Features: {features}"
    )
    x = tok(prompt, return_tensors="pt")  # transformam prompt in tensori
    y = mdl.generate(**x, max_new_tokens=max_new_tokens)  # generam text
    return tok.decode(y[0], skip_special_tokens=True)  # decodam textul

# generam explicatii pentru fiecare pilot
explanations = []
for _, row in target.iterrows():
    feats = {
        "driver": row["driver"],
        "grid": int(row["grid"]),
        "last5_points": float(row["last5_points"]),
        "last5_avg_finish": float(row["last5_avg_finish"]),
        "last5_avg_grid": float(row["last5_avg_grid"]),
        "dnfs_count_last5": int(row["dnfs_count_last5"]),
        "delta_last2_avg_finish": float(row["delta_last2_avg_finish"]),
        "proba_top10": float(row["proba_top10"])
    }
    exp = explain_prediction(feats)
    explanations.append(exp)

target["explanation"] = explanations

# salvare CSV final cu explicatii
target[['driver', 'grid', 'proba_top10', 'explanation']].to_csv(
    "f1_baku_2025_predictions_with_expl.csv", index=False
)

print("\nExplicatiile + predictiile au fost salvate in 'f1_baku_2025_predictions_with_expl.csv'")

"""
Programul foloseste FastF1 pentru a descarca si organiza date istorice de Formula 1, transformandu-le intr-un set de antrenament. 
Pe baza acestora, se calculeaza diverse statistici (puncte, medii de pozitii, numar de DNF-uri, diferente intre curse) 
pentru a construi feature-uri predictive. Datele sunt apoi folosite pentru a antrena un model de Logistic Regression 
(cu pipeline de scalare) care estimeaza sansele unui pilot de a termina in Top 10. Dupa antrenare, modelul este aplicat pe 
grila cursei de la Baku 2025, generand probabilitati pentru fiecare pilot. Rezultatele sunt salvate in CSV si vizualizate grafic. 
In final, se integreaza un LLM (Flan-T5) care explica predictiile pentru fiecare pilot, generand interpretari textuale bazate pe 
feature-urile calculate.
O posibila limitare a codului este ca modelul nu ia in calcul factori externi greu de anticipat, precum conditiile meteo, 
aparitia safety car-ului.
"""
