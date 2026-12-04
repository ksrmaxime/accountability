# src/keywords_list_generic.py
"""
Pipeline "mots-clés génériques" — LISTE DES MOTS-CLÉS.

Pipeline séparée de la pipeline Accountability principale (download -> step2
-> step3 -> step4a -> step4b, PAS de step5/step6 : discussion du 2026-12-04
avec Maxime — un mot-clé générique comme "la bureaucratie" ne désigne pas un
acteur adressable, donc step5 (Policy vs Entity) perd une bonne partie de son
pouvoir discriminant et step6 (réponse administrative) n'a pas de sens : il
n'existe personne qui puisse répondre "au nom de la bureaucratie").

Deux concepts, chacun bilingue FR/DE (même principe que la pipeline
principale : tous les alias d'un même concept donnent le même `keyword`,
au format "forme FR/forme DE") :
  - Bureaucratie/Bürokratie
  - Administration publique/Öffentliche Verwaltung (avec les 3 déclinaisons
    de l'adjectif allemand : öffentliche/öffentlichen/öffentlicher Verwaltung)

Mots-clés repris de l'exemple fourni par Maxime (GENERIC_KEYWORDS de l'autre
pipeline similaire), restreints aux deux concepts demandés explicitement
("les mots-clés bureaucratie et les mots-clés administration publique, dans
les deux langues, français et allemand") — pas "fonctionnaires"/"Beamte" ni
"Staatsverwaltung"/"Bundesverwaltung" : ce ne sont pas les concepts demandés
ici (le premier désigne des personnes, pas l'administration comme entité ;
les seconds sont des synonymes proches mais non demandés — faciles à
ajouter plus tard si besoin, un concept = une entrée de plus ci-dessous).

Format : {keyword (libellé "FR/DE") : {"fr": [...formes...], "de": [...formes...]}}
Swissdox respecte la casse ; les noms complets sont cherchés insensibles à
la casse côté matching (src/step2_targets_generic.py), donc une seule
graphie de référence suffit ici pour chaque forme.
"""
from __future__ import annotations

GENERIC_KEYWORDS: dict[str, dict[str, list[str]]] = {
    "Bureaucratie/Bürokratie": {
        "fr": ["bureaucratie"],
        "de": ["Bürokratie"],
    },
    "Administration publique/Öffentliche Verwaltung": {
        "fr": ["administration publique"],
        # öffentliche.n.r Verwaltung : déclinaisons de l'adjectif selon le cas
        "de": ["öffentliche Verwaltung", "öffentlichen Verwaltung", "öffentlicher Verwaltung"],
    },
}
