# src/step2_targets_generic.py
"""
Step 2 (pipeline "mots-clés génériques") — reconnaissance des deux concepts
génériques (bureaucratie, administration publique) dans le texte des
articles. Même esprit que src/step2_targets.py (matching phrase par phrase,
noms complets insensibles à la casse, mot entier, apostrophes
interchangeables, plus long d'abord) mais considérablement simplifié :
aucune abréviation, aucune ambiguïté entre cibles, aucun département / date
de transfert / conseiller fédéral à gérer — les deux concepts sont
indépendants l'un de l'autre et stables dans le temps.

Mots-clés : src/keywords_list_generic.py.

Public API (même forme que src/step2_targets.py, pour que
scripts/step2_clean_targets_generic.py reste un quasi-clone de
scripts/step2_clean_targets.py) :
  build_pattern()       -> Matcher
  resolve_sentence(...)  -> remplit found/counts, comme l'original
  target_metadata(keyword, pubtime, language) -> dict de métadonnées de ligne
  reference_table()     -> DataFrame (équivalent du keywords_reference.csv)
"""
from __future__ import annotations

import re

try:
    from src.keywords_list_generic import GENERIC_KEYWORDS
except ImportError:  # src/ directement sur le sys.path
    from keywords_list_generic import GENERIC_KEYWORDS

# Libellé de target_type pour cette pipeline uniquement — distinct des 4
# labels de la pipeline principale (Federal Department / Administrative Unit
# / Independent Agency / Federal Councillor) pour qu'on ne les confonde
# jamais si les deux sorties sont un jour comparées côte à côte.
GENERIC_CONCEPT = "Generic Concept"


def _norm_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _apostrophe_variants(term: str) -> list[str]:
    if "'" not in term and "’" not in term:
        return [term]
    base = term.replace("’", "'")
    return [base, base.replace("'", "’")]


def _to_regex(term: str) -> str:
    pat = re.escape(_norm_spaces(term)).replace(r"\ ", r"\s+")
    return re.sub(r"['’]", "['’]", pat)


class Matcher:
    """Une seule alternance, casse insensible, mot entier (comme
    src/step2_targets.py mais sans la distinction nom/abréviation : aucun des
    deux concepts génériques n'a d'abréviation sensible à la casse)."""

    def __init__(self) -> None:
        entries: list[tuple[str, str]] = []  # (surface, keyword)
        for keyword, by_lang in GENERIC_KEYWORDS.items():
            for forms in by_lang.values():
                for form in forms:
                    for surface in _apostrophe_variants(_norm_spaces(form)):
                        entries.append((surface, keyword))
        if not entries:
            raise AssertionError("GENERIC_KEYWORDS est vide")
        # plus long d'abord, pour qu'"administration publique" ne soit jamais
        # coupé court par un terme plus court qui en serait un sous-ensemble
        entries.sort(key=lambda e: len(e[0]), reverse=True)
        alt = "|".join(_to_regex(s) for s, _ in entries)
        self._rx = re.compile(r"(?<!\w)(?:" + alt + r")(?!\w)", re.IGNORECASE)
        self._lookup: dict[str, str] = {_norm_spaces(s).lower(): kw for s, kw in entries}

    def finditer(self, text: str):
        for m in self._rx.finditer(text):
            yield m.start(), m.group(0)

    def resolve(self, surface: str) -> str:
        """Texte matché (tel qu'écrit dans l'article) -> keyword canonique."""
        return self._lookup.get(_norm_spaces(surface).lower(), "")


def build_pattern() -> Matcher:
    return Matcher()


def resolve_sentence(sentence: str, pattern: Matcher, lang, day, offset: int,
                      found: dict[str, dict[str, int]], counts: dict[str, int]) -> None:
    """Même signature/contrat que src/step2_targets.py.resolve_sentence :
    ajoute à `found` {keyword: {forme telle qu'écrite: 1re position}} et
    compte les mentions dans `counts`. `lang`/`day` ne servent à rien ici
    (pas de règle de contexte, pas de partage de terme entre cibles) mais
    sont conservés dans la signature pour que
    scripts/step2_clean_targets_generic.py appelle cette fonction exactement
    comme l'original appelle la sienne."""
    for start, text in pattern.finditer(sentence):
        keyword = pattern.resolve(text)
        if not keyword:
            continue
        found.setdefault(keyword, {}).setdefault(" ".join(text.split()), offset + start)
        counts[keyword] = counts.get(keyword, 0) + 1


def target_metadata(keyword: str, pubtime=None, language=None) -> dict:
    """Colonnes de métadonnées d'une ligne article x cible générique. Pas de
    département / statut / conseiller : ces colonnes existent quand même,
    à None, pour que le schéma de sortie reste lisible et extensible (si un
    concept générique rattaché à un département précis est ajouté plus
    tard) sans que step3/4a/4b aient besoin d'être changés."""
    fr_de = keyword.split("/", 1)
    name_fr = fr_de[0] if fr_de else keyword
    name_de = fr_de[1] if len(fr_de) > 1 else None
    return {
        "keyword_abbrev": keyword,
        "target_type": GENERIC_CONCEPT,
        "target_status": "current",
        "parent_dept": None,
        "department": None,
        "department_en": None,
        "target_name_fr": name_fr,
        "target_name_de": name_de,
        "target_name_en": None,
        "target_abbrev_fr": None,
        "target_abbrev_de": None,
        "target_abbrev_en": None,
    }


def reference_table():
    """Une ligne par concept générique : équivalent du keywords_reference.csv
    de la pipeline principale (documente ce que ce run a cherché)."""
    import pandas as pd

    rows = []
    for keyword, by_lang in GENERIC_KEYWORDS.items():
        rows.append({
            "keyword": keyword,
            "target_type": GENERIC_CONCEPT,
            "n_surfaces": sum(len(v) for v in by_lang.values()),
            "surfaces_fr": " | ".join(by_lang.get("fr", [])),
            "surfaces_de": " | ".join(by_lang.get("de", [])),
        })
    return pd.DataFrame(rows)
