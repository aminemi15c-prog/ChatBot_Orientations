"""Chatbot d'orientation : correction, détection d'intention, préférences.

Installation : pip install scikit-learn
Lancement    : python chatbot_orientation.py
Le fichier intents_chatbot_orientation.json doit être dans le même dossier.
"""
import json
import random
import re
import unicodedata
from difflib import get_close_matches
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

DOSSIER = Path(__file__).resolve().parent
SEUIL = 0.25  # en dessous, l'intention est considérée comme inconnue

# --- LEXIQUE : valeur enregistrée -> expressions reconnues (sans accents) ---
LEXIQUE = {
    "interets": {
        "intelligence artificielle": ["intelligence artificielle", "ia", "machine learning", "deep learning"],
        "data": ["data", "donnees", "data science", "statistiques"],
        "développement web": ["developpement web", "sites web", "site web", "pages web"],
        "applications mobiles": ["applications mobiles", "application mobile", "mobile"],
        "programmation": ["programmation", "programmer", "coder"],
        "cybersécurité": ["cybersecurite", "securite informatique"],
        "réseaux": ["reseaux", "reseau"],
        "cloud": ["cloud", "cloud computing"],
        "design": ["design"],
        "robotique": ["robots", "robotique", "automatisation"],
    },
    "competences": {
        "Python": ["python"], "Java": ["java"], "JavaScript": ["javascript"],
        "HTML": ["html"], "CSS": ["css"], "SQL": ["sql"], "PHP": ["php"],
        "C": ["langage c"], "Pandas": ["pandas"], "TensorFlow": ["tensorflow"],
        "algorithmique": ["algorithmes", "algorithmique"],
        "mathématiques": ["mathematiques", "maths"],
    },
    "outils": {
        "Excel": ["excel"], "Power BI": ["power bi", "powerbi"],
        "Git": ["git", "github"], "Docker": ["docker"],
    },
    "metiers": {
        "data analyst": ["data analyst", "analyste de donnees"],
        "data scientist": ["data scientist"],
        "développeur web": ["developpeur web"],
        "développeur mobile": ["developpeur mobile"],
        "développeur": ["developpeur", "developpeuse"],
        "ingénieur IA": ["ingenieur ia"],
        "administrateur de bases de données": ["administrateur de bases de donnees"],
        "spécialiste cybersécurité": ["specialiste en cybersecurite"],
    },
    "niveau": {
        "technicien spécialisé": ["technicien specialise"],
        "technicien": ["technicien"],
        "bac": ["bac", "baccalaureat"],
        "licence": ["licence"],
        "débutant": ["debutant", "debutante", "aucune experience"],
        "intermédiaire": ["intermediaire"],
        "avancé": ["avance", "expert"],
    },
}

# Abréviations et fautes fréquentes que la similarité seule corrige mal
ALIAS = {
    "bjr": "bonjour", "slt": "salut", "slm": "salam", "cv": "ça va", "cava": "ça va",
    "stp": "s'il te plaît", "svp": "s'il vous plaît", "veu": "veux", "veut": "veux",
    "cnx": "connais", "salaau": "salam", "pk": "pourquoi", "bcp": "beaucoup", "mrc": "merci",
}

# Mots corrects à ne jamais modifier (complète le vocabulaire du fichier JSON)
MOTS_EN_PLUS = """oui non pas plus moins très aussi avec sans pour mais donc alors car mon ma mes
ton ta tes son sa ses nous vous ils elle elles suis es est sommes êtes sont ai as avons avez ont
veux peux dois fais vais aime adore préfère connais maitrise niveau bac licence technicien
spécialisé débutant intermédiaire avancé expert devenir travailler étudier apprendre
pandas tensorflow excel power git github docker php css html sql java javascript python
quitter rien jamais encore déjà bien peu beaucoup profil objectif"""


def sans_accents(texte):
    texte = unicodedata.normalize("NFD", texte.lower())
    return "".join(c for c in texte if unicodedata.category(c) != "Mn")


MOT = re.compile(r"[^\W\d_]+")


class Correcteur:
    """Corrige les fautes à partir du vocabulaire du chatbot."""

    def __init__(self, phrases):
        textes = list(phrases) + [MOTS_EN_PLUS]
        textes += [e for groupe in LEXIQUE.values() for liste in groupe.values() for e in liste]
        self.vocabulaire = {}  # forme sans accents -> forme accentuée
        for texte in textes:
            for mot in MOT.findall(texte.lower()):
                cle = sans_accents(mot)
                # on préfère la forme avec accents
                if cle not in self.vocabulaire or mot != cle:
                    self.vocabulaire[cle] = mot

    def corriger_mot(self, mot):
        cle = sans_accents(mot)
        if cle in ALIAS:
            return ALIAS[cle]
        if cle in self.vocabulaire or len(cle) < 4:
            return mot
        proches = get_close_matches(cle, list(self.vocabulaire), n=1, cutoff=0.75)
        return self.vocabulaire[proches[0]] if proches else mot

    def corriger(self, phrase):
        return MOT.sub(lambda m: self.corriger_mot(m.group(0)), phrase)


# --- PRÉFÉRENCES (dictionnaire) ---------------------------------------------
def nouveau_profil():
    return {"interets": [], "competences": [], "outils": [], "metiers": [],
            "niveau": [], "objectif": None, "intention": None, "etape": None}


NEGATION = re.compile(r"\b(pas|jamais|aucune?|ni)\b")


def extraire_preferences(phrase, profil):
    """Ajoute au profil les informations trouvées et retourne les nouveautés."""
    nouveautes = {}
    # La phrase est découpée pour limiter la portée d'une négation
    for partie in re.split(r"[.,;!?]|\bmais\b|\bpar contre\b", sans_accents(phrase)):
        trouves = []
        for categorie, groupe in LEXIQUE.items():
            for valeur, expressions in groupe.items():
                for expression in expressions:
                    m = re.search(rf"\b{re.escape(expression)}\b", partie)
                    if m:
                        trouves.append((categorie, valeur, m.start(), m.end()))
                        break
        for categorie, valeur, debut, fin in trouves:
            # "technicien" est ignoré dans "technicien spécialisé", etc.
            inclus = any(c == categorie and d <= debut and fin <= f and f - d > fin - debut
                         for c, _, d, f in trouves)
            # "aucune expérience" est un niveau, pas une négation à ignorer
            nie = categorie != "niveau" and NEGATION.search(partie[:debut])
            if inclus or nie:
                continue
            if valeur not in profil[categorie]:
                profil[categorie].append(valeur)
                nouveautes.setdefault(categorie, []).append(valeur)
    return nouveautes


# --- CHATBOT ------------------------------------------------------------------
QUESTIONS = {
    "interets": "Quels sont vos centres d'intérêt ? (IA, data, développement web...)",
    "competences": "Quelles compétences avez-vous ? (Python, SQL, HTML, Excel...)",
    "niveau": "Quel est votre niveau ? (bac, technicien, technicien spécialisé, débutant...)",
    "objectif": "Quel est votre objectif professionnel ?",
}


class Chatbot:
    def __init__(self, fichier=DOSSIER / "intents_chatbot_orientation.json"):
        with open(fichier, encoding="utf-8") as f:
            intents = json.load(f)["intents"]
        phrases = [p for i in intents for p in i["patterns"]]
        etiquettes = [i["tag"] for i in intents for _ in i["patterns"]]
        self.reponses = {i["tag"]: i["responses"] for i in intents}
        self.correcteur = Correcteur(phrases)
        # mots + groupes de lettres : tolère les petites fautes restantes
        self.modele = make_pipeline(
            make_union(
                TfidfVectorizer(preprocessor=sans_accents, ngram_range=(1, 2)),
                TfidfVectorizer(preprocessor=sans_accents, analyzer="char_wb", ngram_range=(3, 5)),
            ),
            LogisticRegression(C=10, max_iter=2000),
        ).fit(phrases, etiquettes)
        self.profil = nouveau_profil()

    def detecter_intention(self, phrase):
        probas = self.modele.predict_proba([phrase])[0]
        i = probas.argmax()
        score = float(probas[i])
        intention = str(self.modele.classes_[i]) if score >= SEUIL else "inconnu"
        return intention, score

    def recommandation(self):
        p = self.profil
        indices = set(p["interets"] + p["competences"] + p["outils"] + p["metiers"])
        data = {"intelligence artificielle", "data", "robotique", "Pandas", "TensorFlow",
                "mathématiques", "Power BI", "data analyst", "data scientist", "ingénieur IA"}
        dev = {"développement web", "applications mobiles", "programmation", "design",
               "HTML", "CSS", "JavaScript", "Java", "PHP", "développeur", "développeur web",
               "développeur mobile"}
        a, b = len(indices & data), len(indices & dev)
        if a == b:
            piste = "les deux pistes (IA / Data ou Développement Digital) restent ouvertes"
        else:
            piste = "la piste " + ("IA / Data" if a > b else "Développement Digital")
        return (f"D'après votre profil, {piste}. Ceci est indicatif : vérifiez les filières "
                "et conditions d'accès sur la liste officielle du pôle.")

    def question_suivante(self):
        for champ, question in QUESTIONS.items():
            if not self.profil[champ]:
                self.profil["etape"] = champ
                return question
        self.profil["etape"] = None
        return self.recommandation()

    def repondre(self, message):
        corrige = self.correcteur.corriger(message.strip())
        intention, score = self.detecter_intention(corrige)
        etape = self.profil["etape"]
        nouveautes = {}

        if intention == "recommencer":
            self.profil = nouveau_profil()
        else:
            nouveautes = extraire_preferences(corrige, self.profil)

        # Réponse à la question d'objectif : on garde la phrase telle quelle
        repond_objectif = (etape == "objectif" and corrige
                           and intention not in ("au_revoir", "recommencer", "reformulation", "inconnu"))
        if repond_objectif:
            self.profil["objectif"] = corrige

        self.profil["intention"] = intention
        en_parcours = etape and (repond_objectif or nouveautes)

        if intention in ("au_revoir", "recommencer") and not en_parcours:
            reponse = random.choice(self.reponses[intention])
            if intention == "au_revoir":
                self.profil["etape"] = None
            else:
                reponse += " " + self.question_suivante()
        elif en_parcours:
            reponse = "Merci, c'est noté. " + self.question_suivante()
        else:
            reponse = random.choice(self.reponses[intention])
            if intention == "orientation":
                reponse += " " + self.question_suivante()
            elif etape:
                reponse += " " + QUESTIONS[etape]

        return {"message": message, "corrige": corrige, "intention": intention,
                "score": round(score, 2), "reponse": reponse}


def main():
    bot = Chatbot()
    print("Chatbot d'orientation prêt. Écrivez 'au revoir' ou 'quitter' pour terminer.")
    while True:
        try:
            message = input("\nVous : ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not message:
            continue
        if message.lower() == "quitter":
            break
        r = bot.repondre(message)
        if r["corrige"] != message:
            print("(Corrigé :", r["corrige"] + ")")
        print(f"(Intention : {r['intention']}, score {r['score']:.0%})")
        print("Chatbot :", r["reponse"])
        if r["intention"] == "au_revoir":
            break
    print("\nPréférences enregistrées :")
    print(json.dumps(bot.profil, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
