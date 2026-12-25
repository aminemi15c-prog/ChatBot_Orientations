readme_content = """# Chatbot d'Orientation Scolaire - Pôle Développement Digital & IA

Ce projet implémente un chatbot intelligent d'orientation scolaire basé sur un réseau de neurones artificiels (Keras/TensorFlow) et du traitement du langage naturel (spaCy). Il aide les étudiants et futurs apprenants à découvrir les filières, compétences, programmes et métiers liés au pôle Développement Digital et IA.

## Fonctionnalités

- **Correction d'orthographe et normalisation :** Utilisation de spaCy pour la lemmatisation, d'une liste d'alias personnalisés pour les abréviations et de PySpellChecker pour corriger les fautes de frappe de manière robuste.
- **Classification d'intentions :** Un réseau de neurones multicouche classifie les requêtes de l'utilisateur parmi 14 intentions différentes (Salutations, Métiers, Programmes, etc.).
- **Gestion du profil de l'utilisateur :** Suivi dynamique des compétences, intérêts et objectifs de l'utilisateur tout au long de la conversation.

## Structure du Projet

- `chatbot_orientation.py` : Logique interne du chatbot et traitement du profil utilisateur.
- `intents_chatbot_orientation.json` : Base de connaissances et dictionnaire d'intentions.
- `requirements.txt` : Liste des dépendances Python requises.
- `README.md` : Guide d'installation et d'utilisation.

## Installation et Lancement

1. Installez les dépendances nécessaires :
   ```bash
   pip install -r requirements.txt
   python -m spacy download fr_core_news_sm
   ```

2. Assurez-vous d'avoir les fichiers `intents_chatbot_orientation.json` et `chatbot_orientation.py` dans le même répertoire.

3. Entraînez le modèle et lancez le chatbot via votre script de démonstration.
"""
