# Rapport scientifique – Projet Deep Learning EMSI

**Titre :** Conception, implémentation, comparaison et analyse critique de modèles de deep learning pour données tabulaires, images et séquences

**Étudiante :** Tahrane Jihane  
**Année universitaire :** 2025–2026

---

## 1. Introduction

Ce projet vise à démontrer la capacité à adapter une architecture de deep learning à la nature des données étudiées. Il couvre trois cadres complémentaires :

- **Partie I** : classification tabulaire avec un MLP (Breast Cancer Wisconsin)
- **Partie II** : classification d'images avec un CNN (Fashion-MNIST)
- **Partie III** : traduction séquentielle avec RNN / LSTM / GRU et Seq2Seq (corpus anglais-français)

Chaque partie comprend une base théorique, une implémentation PyTorch, des expériences comparatives et une analyse critique.

---

## 2. Partie I – MLP et ingénierie PyTorch

### 2.1 Objectifs et méthodologie

**Dataset :** Breast Cancer Wisconsin (30 features numériques, classification binaire malignant/benign).

**Préparation :** normalisation `StandardScaler`, split train/validation/test (70/15/15), stratification des classes.

**Implémentations :**
- `MLPSequential` : version `nn.Sequential`
- `MLPCustom` : classe personnalisée avec couches explicites

**Initialisations testées :** Xavier, constante (0.01), gaussienne (σ=0.05).

**Métriques :** accuracy, precision, recall, F1-score, matrice de confusion.

### 2.2 Résultats

Fichiers générés :
- `results/partie1_init_comparison.csv`
- `results/partie1_architecture_comparison.csv`
- `results/partie1_classification_report.txt`
- `figures/partie1_confusion_matrix.png`
- `models/partie1_mlp_best.pth`

### 2.3 Question de synthèse – Partie I

> *Dans quelle mesure un MLP bien paramétré constitue-t-il une solution pertinente pour la classification tabulaire sur un dataset réel ?*

Un MLP avec normalisation, dropout et initialisation Xavier est pertinent sur ce dataset car les features sont numériques et de dimension modérée (30). Les performances obtenues (accuracy et F1 élevés) confirment que le MLP capture des frontières non-linéaires.

**Limites :** sensibilité à l'initialisation (visible dans `partie1_init_comparison.csv`), absence d'interprétabilité native, risque de sur-apprentissage sur des jeux bruités, et incapacité à exploiter une structure spatiale ou temporelle.

Réponse détaillée : `results/partie1_synthese.txt`

---

## 3. Partie II – CNN et vision par ordinateur

### 3.1 Objectifs et méthodologie

**Dataset :** Fashion-MNIST (28×28, 10 classes).

**Travail réalisé :**
1. Calculs manuels de corrélation croisée 2D, max-pooling et average-pooling
2. Comparaison avec `F.conv2d` et `F.max_pool2d` (`results/partie2_manual_vs_pytorch.txt`)
3. CNN inspiré de LeNet avec ablations (padding, stride, pooling, filtres, conv 1×1)
4. Comparaison MLP vs CNN sur le même dataset
5. Visualisation des cartes de caractéristiques (`figures/partie2_feature_maps.png`)

### 3.2 Question de synthèse – Partie II

> *Pourquoi un CNN est-il plus pertinent qu'un MLP pour une tâche de classification d'images ?*

Le CNN exploite la **localité spatiale** (convolution locale), le **partage des poids** (même filtre sur toute l'image) et la **hiérarchie des représentations** (couches successives). Le MLP aplatit l'image en vecteur et perd la structure 2D.

Les ablations montrent que le padding préserve l'information en bordure, le stride réduit la résolution, le max-pooling capture les activations dominantes, et la conv 1×1 mélange les canaux sans changer la résolution spatiale.

Réponse détaillée : `results/partie2_synthese.txt`

---

## 4. Partie III – RNN, LSTM, GRU et Seq2Seq

### 4.1 Objectifs et méthodologie

**Corpus :** 30 paires anglais-français (type Tatoeba simplifié).

**Pipeline :** tokenisation, vocabulaire avec tokens spéciaux (`<pad>`, `<sos>`, `<eos>`, `<unk>`), padding, mini-lots.

**Modèle :** encodeur-décodeur récurrent (RNN, LSTM, GRU).

**Entraînement :** teacher forcing, gradient clipping (`clip_grad_norm_`).

**Décodage :** greedy et beam search (largeur 3).

**Métriques :** perplexité et BLEU simplifié.

### 4.2 Question de synthèse – Partie III

> *Dans quelle mesure les architectures récurrentes permettent-elles de modéliser efficacement une séquence réelle ?*

Les RNN modélisent P(y|x) par factorisation séquentielle. Le RNN simple souffre du gradient vanishing ; LSTM et GRU ajoutent des portes de mémoire. Le schéma encodeur-décodeur sépare l'encodage de la source et la génération de la cible, indispensable pour la traduction.

Le gradient clipping stabilise l'entraînement (comparer `partie3_gradient_clipping.csv`). Le beam search améliore souvent le BLEU vs greedy.

Réponse détaillée : `results/partie3_synthese.txt`

---

## 5. Question transversale finale

> *Comment le deep learning adapte-t-il ses architectures à la structure des données ?*

| Type de données | Architecture | Justification |
|-----------------|-------------|---------------|
| Tabulaire | MLP | Features indépendantes en entrée, pas de structure spatiale |
| Images | CNN | Localité, invariance par translation, hiérarchie visuelle |
| Séquences | RNN/LSTM/GRU/Seq2Seq | Dépendances temporelles, modélisation autorégressive |

Le paradigme d'apprentissage supervisé reste le même (fonction de perte, rétropropagation, optimisation), mais la **géométrie des données** impose une architecture adaptée : vecteur plat (MLP), grille 2D (CNN), séquence ordonnée (RNN).

---

## 6. Limites et conclusion

- Partie III : corpus réduit (30 phrases), métriques indicatives
- Pas de mécanisme d'attention (Transformer)
- Rapport complété par les sorties expérimentales dans `results/` et `figures/`

**Conclusion :** Le projet démontre la maîtrise de PyTorch sur trois types de données, avec expériences comparatives, visualisations et interprétation scientifique des résultats.

---

## 7. Guide d'exécution

```bash
cd deeplearning
.venv\Scripts\activate
python src/partie1_mlp.py
python src/partie2_cnn.py
python src/partie3_seq2seq.py
# ou tout d'un coup :
python src/run_all.py
streamlit run app.py
```
