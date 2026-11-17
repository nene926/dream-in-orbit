# Soutenance : comprendre et défendre le projet

Trame de 5 minutes à adapter à la durée officielle. Ne récite pas une partie que tu ne sais pas expliquer.

## 0:00 — Le problème

Nous prédisons le courant de 33 circuits heure par heure à partir du planning du satellite et de ses sept premiers jours réels. Après cette initialisation, la simulation n'a plus accès aux consommations futures. Le score est la racine de la moyenne des erreurs au carré sur les cellules observées.

## 0:40 — Notre première mesure

La constante donnait 0,105753. Nous avons décomposé l'erreur par circuit : trois circuits concentraient environ 70 % de l'erreur quadratique. Cela nous a conduits à examiner les régimes de fonctionnement et à tester des spécialistes.

## 1:20 — Ce qui a été construit

Nous avons aligné les modes, communications, angles solaires, commandes et événements sur une grille horaire. Les chevauchements et absences de couverture sont explicitement représentés. Les statistiques de normalisation viennent de l'entraînement.

Le modèle final combine à parts égales deux branches : un ensemble de GRU résiduels avec deux spécialistes denses, et un ensemble dense utilisant le contexte. Le contexte est calibré avec le biais observé pendant les sept jours autorisés. Trois graines sont moyennées sans choisir celle qui obtient le meilleur score externe.

## 2:20 — Démonstration

Ouvrir demo.html dans un navigateur. Montrer NPWD2551 à J0 puis J365 : commenter un échec autant qu'une bonne prédiction. Passer à NPWD2451. Montrer ensuite l'erreur par blocs de 30 jours et les contributions des circuits. La bande représente une dispersion entre modèles, pas un intervalle de confiance calibré.

## 3:20 — Résultat et échecs

Le modèle retenu obtient 0,091278 : 13,69 % de RMSE en moins que la constante, sur 530409 valeurs. Ce n'est ni 13,69 points de précision, ni un score du test caché. Les derniers essais de calibration selon le planning et de moyenne des poids ont été rejetés. Le GRU seul n'a pas démontré de gain face au MLP comparable.

## 4:10 — Limites et reproductibilité

Année 2 a été utilisée pendant le développement : elle n'est plus une estimation indépendante. Les périodes et graines internes réduisent le risque de sélection opportuniste sans l'annuler. Deux réentraînements complets ont produit les mêmes paramètres dans l'environnement Linux documenté. La vérification Windows et le test caché restent à confirmer. La simulation finale utilise une composante récurrente ; la prédiction combinée n'est pas réinjectée dans les GRU.

## Questions à maîtriser

- **Pourquoi pas un réseau plus gros ?** Le gain n'est pas démontré ; la capacité supplémentaire peut apprendre des régimes propres à l'entraînement.
- **Pourquoi 50/50 ?** Coefficient fixé avant l'évaluation du mélange ; il n'a pas été optimisé sur les réponses d'année 2.
- **Qu'est-ce que la calibration ?** Pour chaque circuit et membre dense, nous calculons le résidu moyen sur les sept jours initiaux et ajoutons ce décalage aux prédictions futures, puis bornons à zéro.
- **Où est la mémoire ?** Dans l'état caché des GRU et les historiques causaux des variables ; les spécialistes denses ne sont pas autorégressifs.
- **Pourquoi une RMSE globale ?** Le cahier des charges note toutes les cellules ensemble. Les grandes erreurs contribuent davantage car elles sont élevées au carré.
- **Peut-on garantir le score final ?** Non. Les régimes du test caché peuvent différer.
- **Pourquoi une courbe de dérive ne suffit-elle pas ?** La difficulté des opérations change au cours du temps ; une hausse de RMSE ne prouve pas à elle seule une accumulation autorégressive.
- **Les assistants IA ?** Utilisés pour coder, rechercher et analyser. Le dépôt documente les tests ; il faut pouvoir expliquer personnellement les fonctions essentielles.

## Lecture de code prioritaire

1. predict_final.py : mélange et sortie CSV.
2. predict_context_calibrated.py : séparation initialisation / futur et correction du biais.
3. predict_gru.py : initialisation puis recyclage des prédictions.
4. features_ftl.py : recouvrement des intervalles.
5. train_final.py : paramètres figés et entraînement complet.

Le bonus pilote n'est pas réalisé. Ne pas présenter une optimisation du planning comme validée : elle demanderait des contraintes opérationnelles et un contrôle hors des régimes appris.
