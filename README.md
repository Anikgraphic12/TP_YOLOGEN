# Détection de manuscrits médiévaux avec YOLO OBB

Projet de détection de zones textuelles dans des manuscrits médiévaux à l’aide de YOLO et des Oriented Bounding Boxes (OBB).

---

## Présentation du projet

Ce projet utilise un modèle YOLO préentraîné hébergé sur Hugging Face afin de détecter automatiquement des régions textuelles dans une image de manuscrit médiéval.

Le pipeline réalise les étapes suivantes :

1. Téléchargement du modèle depuis Hugging Face
2. Chargement du modèle YOLO
3. Analyse d’une image de manuscrit
4. Détection des zones textuelles orientées (OBB)
5. Génération :
   - d’une image annotée
   - d’un fichier JSON contenant les coordonnées des détections

---

## Pourquoi utiliser les OBB ?

Les modèles YOLO classiques utilisent des boîtes droites alignées sur les axes (AABB).

Dans les manuscrits médiévaux, certaines zones textuelles sont inclinées ou irrégulières.

Les OBB (Oriented Bounding Boxes) permettent :
- une détection orientée
- une meilleure représentation des zones manuscrites
- un encadrement plus précis

Chaque boîte est définie par 4 points (8 coordonnées).

---

## Technologies utilisées

- Python
- Ultralytics YOLO
- Hugging Face Hub
- Pillow (PIL)

---

## Installation

Installer les dépendances :

```bash
pip install ultralytics huggingface_hub pillow matplotlib
