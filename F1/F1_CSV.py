import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# 1. Incarcare date

train_path = "f1_training_dataset_2023_2024.csv"
target_path = "f1_target_grid_2025_monza.csv"

train = pd.read_csv(train_path) # train: 2023-2024
target = pd.read_csv(target_path) # target: 2025

print("Train shape:", train.shape)
print("Target shape:", target.shape)

# 2. Preprocesare + Feature engineering

train = train.drop_duplicates() # se elimina dublurile

numeric_cols = ["grid", "finish_position", "last5_points",
                "last5_avg_finish", "last5_avg_grid", "dnfs_pct"] # se defineste o lista pentru coloanele tratate ca numeric

for col in numeric_cols:
    if col in train.columns:
        train[col] = pd.to_numeric(train[col], errors="coerce") # pentru fiecare coloana din numeric_cols, daca exita in train, se converteste in numeric, iar daca nu, pune NaN

train[numeric_cols] = train[numeric_cols].fillna(train[numeric_cols].median()) # se inlocuiesc NaN cu mediana

# target pentru clasificare: top10
train["top10"] = (train["finish_position"] <= 10).astype(int) # creeaza coloana top10 in train completata cu 1 daca pilotul a terminat in top10 si cu 0 daca nu
train['dnfs_count_last5'] = train.groupby('driver')['status'].transform(lambda x: (x == 'DNF').rolling(5, min_periods=1).sum())
features = ["grid", "last5_points", "last5_avg_finish", "last5_avg_grid", "dnfs_count_last5"]

# 3. Antrenare model numeric

X = train[features] # X contine feature-urile necesare prezicerii rezultatului
y = train["top10"] # y contine ceea ce vrem sa prezicem -> daca pilotul intra sau nu in top10

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42) # impartirea in subseturi: 20% merg in validare, 80% raman pentru antrenare

pipe = Pipeline([ #obiect care combina mai multe etape
    ('scaler', StandardScaler(with_mean=False)), #normalizeaza feature-urile numeric
    ('clf', LogisticRegression(max_iter=200)) #modelul pentru prezicerea probabilitatii ca un pilot sa fie top10
])

pipe.fit(X_train, y_train) # instruiește pipeline-ul să învețe relația dintre X și y folosind datele de antrenament
proba = pipe.predict_proba(X_val)[:, 1] # returneaza o matrice [n_samples, n_classes] cu probabilitatile pentru fiecare clasa, [:, 1] ia coloana cu probabilitatea clasei pozitive (top10 = 1)
print("Validation AUC:", roc_auc_score(y_val, proba))
y_pred = (proba >= 0.5).astype(int)
print("Accuracy:", accuracy_score(y_val, y_pred))

# 4. Pregatire target + Predictii finale

Xt = target[['grid']].copy()
Xt['last5_points'] = 0
Xt['last5_avg_finish'] = 0.0
Xt['last5_avg_grid'] = 0.0
#Xt['dnfs_pct'] = 0
Xt['dnfs_count_last5'] = 0

# istoric pentru fiecare pilot
for driver in target['driver']: # se itereaza pilot cu pilot din grila pentru cursa urmatoare
    driver_data = train[train['driver'] == driver].sort_values('date', ascending=False).head(5) # se filtreaza pentru fiecare pilot ultimele 5 curse dupa data
    if not driver_data.empty:
        Xt.loc[target['driver'] == driver, 'last5_points'] = driver_data['points'].sum() # se face suma punctelor acumulate in ultimele 5 curse
        Xt.loc[target['driver'] == driver, 'last5_avg_finish'] = driver_data['finish_position'].mean() # se face media pozitiilor de finish in ultimele 5 curse
        Xt.loc[target['driver'] == driver, 'last5_avg_grid'] = driver_data['grid'].mean() # se face media pozitiilor din grila in ultimele 5 curse
        #Xt.loc[target['driver'] == driver, 'dnfs_pct'] = (driver_data['status'] == 'DNF').mean() # se calculeaza procentul de curse DNF din ultimele 5 curse
        Xt.loc[target['driver'] == driver, 'dnfs_count_last5'] = (driver_data['status'] == 'DNF').sum() # se calculeaza suma dnf-urilor din ultimele 5 curse

Xt = Xt.fillna(Xt.median())

# predicții
target['proba_top10'] = pipe.predict_proba(Xt[features])[:, 1]

# modificare importanta: copiem si feature-urile din Xt in target
# ca sa existe pentru LLM (evitam KeyError)
for col in Xt.columns:
    target[col] = Xt[col].values

# salvare CSV
target[['driver', 'constructor', 'grid', 'proba_top10']].to_csv('f1_monza_2025_predictions.csv', index=False)
print("\nPredictiile au fost salvate în 'f1_monza_2025_predictions.csv'")
print(target[['driver', 'constructor', 'grid', 'proba_top10']].head())

# grafic
plt.figure(figsize=(12, 6))
target.sort_values('proba_top10', ascending=False, inplace=True)
plt.bar(target['driver'], target['proba_top10'], color='green')
plt.xticks(rotation=90)
plt.title('Probabilitate Top 10 – Monza 2025')
plt.ylabel('Probabilitate')
plt.xlabel('Pilot')
plt.tight_layout()
plt.show()


# 5. Explicatii cu LLM (predicitii + QA despre circuit)

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Alegem un model mic si rapid (merge pe CPU), dar suficient pentru explicatii text
MODEL_NAME = "google/flan-t5-small"

def load_model():
    """
    Functie pentru incarcare model si tokenizer.
    Este apelata o singura data pentru eficienta.
    """
    tok = AutoTokenizer.from_pretrained(MODEL_NAME) # se incarca tokenizer
    mdl = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME) # se incarca modelul
    return tok, mdl

# incarcam modelul global pentru a nu-l reincarca la fiecare apel
tok, mdl = load_model()

def explain_prediction(features: dict, max_new_tokens: int = 120) -> str:
    """
    Genereaza o explicatie in 3-5 propozitii despre sansele unui pilot
    de a termina in top10, folosind DOAR feature-urile furnizate.
    """
    prompt = (
        "Explain in 3-5 concise sentences why the driver is likely to finish in points (Top10), "
        "using only the provided features without inventing facts.\n"
        f"Features: {features}"
    )
    x = tok(prompt, return_tensors="pt")  # transformam textul in input pentru model
    y = mdl.generate(**x, max_new_tokens=max_new_tokens)  # generam output
    return tok.decode(y[0], skip_special_tokens=True)  # decodam rezultatul in text

# QA despre circuite

# incarcam corpusul cu informatii despre circuite
circuit_corpus = pd.read_csv("f1_circuits_corpus.csv")


def ask_circuit_question(question, circuit):
    # folosim coloana "title" din csv
    subset = circuit_corpus[circuit_corpus['title'].str.contains(circuit, case=False, na=False)]

    if subset.empty:
        return f"Nu am găsit informații pentru circuitul {circuit}."

    # construim contextul din toate rândurile găsite
    context = " ".join([str(row.to_dict()) for _, row in subset.iterrows()])

    prompt = f"Întrebare: {question}\nContext: {context}\nRăspuns:"

    inputs = tok(prompt, return_tensors="pt", max_length=512, truncation=True)
    outputs = mdl.generate(**inputs, max_new_tokens=100)

    return tok.decode(outputs[0], skip_special_tokens=True)

# Generare explicatii pentru fiecare pilot prezis

explanations = []
for _, row in target.iterrows():
    # construim dictionarul de feature-uri pentru fiecare pilot
    feats = { # se creaza un dictionar cu feature-urile importante si pobabilitatea calculata de model
        "driver": row["driver"],
        "grid": int(row["grid"]),
        "last5_points": float(row["last5_points"]),
        "last5_avg_finish": float(row["last5_avg_finish"]),
        "last5_avg_grid": float(row["last5_avg_grid"]),
        "dnfs_count_last5": int(row["dnfs_count_last5"]),
        "proba_top10": float(row["proba_top10"])
    }
    exp = explain_prediction(feats)  # generam explicatia cu LLM
    explanations.append(exp) # salveaza explicatiile in coloana explantations

# adaugam explicatiile in DataFrame
target["explanation"] = explanations

# salvam rezultatul final intr-un CSV extins
target[['driver', 'constructor', 'grid', 'proba_top10', 'explanation']].to_csv(
    "f1_monza_2025_predictions_with_expl.csv", index=False
)

print("\nExplicatiile + predictiile au fost salvate in 'f1_monza_2025_predictions_with_expl.csv'")

# Exemplu: QA despre circuitul Monza

question = "What makes Monza unique compared to other circuits?"
answer = ask_circuit_question(question, "Monza")
print("\nQ:", question)
print("A:", answer)
