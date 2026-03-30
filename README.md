# Reseaux LSTM pour la Gestion de Portefeuille

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

## Description

Ce projet implémente une **stratégie de trading market-neutral** basée sur des réseaux **LSTM (Long Short-Term Memory)** pour prédire les mouvements relatifs des actions du **CAC 40**. L'approche s'inspire directement de l'article de recherche :

> **"Deep learning with long short-term memory networks for financial market predictions"**  
> *Fischer, Thomas; Krauss, Christopher (2017)*

La stratégie construit quotidiennement un portefeuille composé de positions **long** sur les actions sous-évaluées et de positions **short** sur les actions surévaluées, permettant d'être neutre par rapport au marché.

## Auteurs

- **Dorian Chanfi**
- **Audrey Ngoloho**
- **Mathis Ribordy**
- **Moritz Von Siemens**

*Projet réalisé dans le cadre du cours "Gestion des risques et construction de portefeuilles" - Master 2*

---

## Table des matières

1. [Principe des réseaux LSTM](#principe-des-réseaux-lstm)
2. [Stratégie de trading](#stratégie-de-trading)
3. [Structure du projet](#structure-du-projet)
4. [Méthodologie](#méthodologie)
5. [Paramètres](#paramètres)
6. [Architecture du modèle](#architecture-du-modèle)
7. [Installation et utilisation](#installation-et-utilisation)
8. [Résultats](#résultats)
9. [Références](#références)

---

## Principe des réseaux LSTM

Les réseaux LSTM sont une variante des réseaux de neurones récurrents (RNN) conçue pour résoudre le problème de l'oubli à long terme. Contrairement aux RNN classiques, les LSTM utilisent une architecture à trois portes :

| Porte | Fonction |
|-------|----------|
| **Forget Gate** (porte d'oubli) | Décide quelles informations supprimer de la mémoire |
| **Input Gate** (porte d'entrée) | Décide quelles nouvelles informations stocker |
| **Output Gate** (porte de sortie) | Détermine la sortie basée sur l'état actuel de la cellule |

Cette architecture permet au réseau de conserver des dépendances temporelles sur de longues séquences, ce qui est particulièrement adapté aux séries financières.

---

## Stratégie de trading

### Principe

Pour chaque jour t et pour chaque action, le modèle LSTM calcule la **probabilité que le rendement de l'action soit supérieur à la médiane** de tous les rendements du marché le lendemain.

Les actions sont ensuite classées par ordre décroissant selon cette probabilité :

- **Top** : Actions avec la plus forte probabilité de surperformance (considérées comme sous-évaluées)
- **Flop** : Actions avec la plus faible probabilité (forte probabilité de sous-performance)

### Construction du portefeuille

La stratégie construit un portefeuille **market-neutral** composé de 2×K actions :

| Position | Description |
|----------|-------------|
| **Long** | Achat des K premières actions du classement |
| **Short** | Vente à découvert des K dernières actions du classement |

Cette approche permet de neutraliser l'exposition au risque de marché global.

---

## Structure du projet

```
Projet/
├── Projet_Chanfi_Ngoloho_Ribordy_VonSiemens.ipynb   # Notebook principal
├── cac40_hist.csv                                    # Composition historique du CAC 40
└── README.md
```

---

## Méthodologie

### 1. Gestion du biais du survivant

Le **biais du survivant** survient lorsque l'on évalue une performance historique en ne considérant que les actifs ayant "survécu" jusqu'à la fin de la période. Pour éviter ce biais, nous avons reconstitué la **composition historique du CAC 40** depuis 2015, incluant les entreprises ayant quitté l'indice.

Sources des données :
- Prix historiques : [Yahoo Finance](https://fr.finance.yahoo.com/)
- Tickers ISIN : [Euronext](https://live.euronext.com/fr/product/indices/FR0003500008-XPAR/market-information)
- Historique de composition : [BNains Archives](https://www.bnains.org/archives/histocac/histocac.php)

### 2. Rolling Window (Fenêtre glissante)

L'étude utilise une approche de **fenêtre glissante** pour s'adapter aux changements de régime des marchés :

```
|<-------- t_train (750 jours) -------->|<-- t_trade (250 jours) -->|
|           Entraînement                 |        Trading            |
                                         |
                                         v
                           Fenêtre glisse de t_trade jours
```

- **Période d'entraînement** : 750 jours (~3 ans)
- **Période de trading** : 250 jours (~1 an)
- Les périodes de trading ne se chevauchent pas
- Le modèle est réentraîné à chaque nouvelle fenêtre

### 3. Calcul des rendements

Pour chaque action s au jour t :

```
R_t^s = (P_t^s / P_{t-1}^s) - 1
```

où P_t^s est le prix de l'action s au jour t.

### 4. Classification

La cible de prédiction est binaire :
- **Classe 1** : Rendement > médiane du marché (surperformance)
- **Classe 0** : Rendement <= médiane du marché (sous-performance)

---

## Paramètres

### Paramètres de la fenêtre glissante

| Paramètre | Valeur | Description |
|-----------|--------|-------------|
| `t_train` | 750 | Jours d'entraînement (~3 ans) |
| `t_trade` | 250 | Jours de trading (~1 an) |
| `seq_len` | 240 | Longueur de la séquence d'entrée |

### Paramètres du réseau

| Paramètre | Valeur | Description |
|-----------|--------|-------------|
| `h_neurons` | 25 | Nombre de neurones cachés LSTM |
| `dropout` | 0.1 | Taux de dropout |
| `learning_rate` | 1e-3 | Taux d'apprentissage (RMSprop) |
| `batch_size` | 64 | Taille du batch |
| `max_epochs` | 3 | Nombre maximum d'époques |
| `patience` | 5 | Patience pour l'arrêt précoce |

### Paramètres de la stratégie

| Paramètre | Valeur | Description |
|-----------|--------|-------------|
| `K` | 3 | Nombre d'actions long/short |
| `f` | 0 | Coûts de transaction |

---

## Architecture du modèle

```
Input: Séquence de 240 rendements normalisés
         │
         ▼
┌─────────────────────────────────┐
│  LSTM (25 neurones, dropout=0.1)│
└─────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│  Dense (2, softmax)             │
│  - Classe 0: Sous-performance   │
│  - Classe 1: Surperformance     │
└─────────────────────────────────┘
         │
         ▼
Output: Probabilité de surperformance
```

**Fonction de perte** : Categorical Cross-Entropy  
**Optimiseur** : RMSprop

---

