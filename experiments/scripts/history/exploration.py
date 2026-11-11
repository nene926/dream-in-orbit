import pandas as pd
import matplotlib.pyplot as plt

# 1. Lire un échantillon des données d'entraînement.
df = pd.read_csv("data/annee1/power.csv", nrows=10_000)

# 2. Convertir les millisecondes en dates lisibles.
df["date"] = pd.to_datetime(df["ut_ms"], unit="ms", utc=True)

# 3. Inspecter le tableau.
print("Dimensions du tableau :", df.shape)
print("\nPremières lignes :")
print(df.head())

print("\nPériode de l'échantillon :")
print(df["date"].min(), "→", df["date"].max())

# 4. Sélectionner trois circuits.
circuits = ["NPWD2402", "NPWD2532", "NPWD2561"]

print("\nStatistiques des trois circuits :")
print(df[circuits].describe())

print("\nValeurs manquantes dans ces circuits :")
print(df[circuits].isna().sum())

# 5. Calculer leur courant moyen pour chaque heure.
horaire = (
    df.set_index("date")[circuits] # équivaut à dire: Utilise les dates pour organiser le tableau, 
    .resample("1h") #garde les trois circuits, regroupe leurs mesures par heure,
    .mean() # puis calcule chaque moyenne.
    
)

# 6. Tracer une courbe par circuit.
axes = horaire.plot(
    subplots=True,
    figsize=(12, 8),
    grid=True,
    legend=True
)

for axe in axes:
    axe.set_ylabel("Courant moyen")

plt.xlabel("Date UTC")
plt.tight_layout()
# Observer les mesures brutes des six premières heures.
debut = df["date"].min()
fin = debut + pd.Timedelta(hours=6)

extrait = df.loc[df["date"] < fin]

plt.figure(figsize=(12, 4))
plt.plot(
    extrait["date"],
    extrait["NPWD2561"],
    marker=".",
    markersize=3,
    linewidth=0.7
)
plt.title("NPWD2561 — mesures brutes sur six heures")
plt.xlabel("Date UTC")
plt.ylabel("Courant mesuré")
plt.grid(True)
plt.tight_layout()

# Afficher les dix valeurs les plus fréquentes de l'échantillon.
print("\nValeurs les plus fréquentes du circuit vert :")
print(df["NPWD2561"].value_counts().head(10))
plt.show()