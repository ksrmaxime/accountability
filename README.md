# Accountability – Media Criticism Pipeline

## Overview

This repository implements an LLM-based pipeline that analyzes Swiss media
coverage of public administration to detect criticism of federal
departments, administrative units, independent agencies and federal
councillors, and to characterize that criticism (who voices it, what it
targets, whether the administration responds).

Two parallel pipelines share the same code, diverging only at the model
backend:

| | Pipeline locale (production) | Pipeline distante |
| --- | --- | --- |
| Modèle | Apertus-8B-Instruct-2509 | Apertus-v1.5-70B |
| Où il tourne | GPU du cluster UNIL (CURNAGL), via `sbatch` | API distante (proxy litellm UNIL -> CSCS), aucun GPU requis |
| Déclenché par | `sbatch_step*_array.sh` (job array, 9 tâches) | `sbatch_step*_remote_test.sh` (`--backend litellm`) |
| Statut | Figée (`src/step{3,4a,4b,5,6}_prompts*.py`, hors step4b-logit, ne doivent plus être modifiés) | Active -- c'est ici que se fait tout le travail d'amélioration des prompts actuellement |

Chaque étape (sauf step4a et step5/6, qui n'ont qu'un seul script
orchestrateur pour les deux backends, dispatché via `--backend`) lit son
propre fichier de prompts par backend ; `src/step4b_logit_utils.py` (la
calibration logit) est partagé, backend-agnostique, et volontairement
jamais modifié directement -- toute nouvelle logique de calibration passe
par l'orchestrateur `scripts/step4b_source_category_logit.py`.

## Pipeline Steps

| Step | Script | Backend local (8B) | Backend distant (70B) | Description |
|------|--------|---------------------|------------------------|--------------|
| download | `scripts/download.py` (+ `scripts/download_merge_years.py`) | -- | -- | Fetches raw articles from Swissdox (single query or one query per year) |
| 2 | `scripts/step2_clean_targets.py` (+ `src/step2_targets.py`) | -- | -- | Dedupes articles, finds every target (department, unit, agency, councillor), one row per unique (article, target) + target metadata |
| 3 | `scripts/step3_criticism_detection.py` | `src/step3_prompts.py` (gelé) | `src/step3_prompts_remote.py` | Is this (article, target) row a criticism? |
| 4a | `scripts/step4a_source_attribution.py` | `src/step4a_prompts.py` (gelé) | `src/step4a_prompts_remote.py` (**gelé aussi, sur consigne explicite**) | Is the criticism attributed to a named actor, or is it journalist framing? |
| 4b | `scripts/step4b_source_category_logit.py` | `src/step4b_logit_prompts.py` (gelé) | `src/step4b_logit_prompts_remote.py` (actif) | Classifies the sourced actor into one of 6 categories, via probes logit calibrés |
| 5 | `scripts/step5_content_type.py` | `src/step5_prompts.py` (gelé) | `src/step5_prompts_remote.py` | Is the criticism about a policy choice or about the target as an entity? |
| 6 | `scripts/step6_admin_response.py` | `src/step6_prompts.py` (gelé) | `src/step6_prompts_remote.py` | Does the target respond to the criticism in the article? |

Chaque `sbatch_*.sh` / `sbatch_*_array.sh` / `sbatch_*_remote_test.sh`
soumet une étape (job unique ou array) ; chaque `sbatch_merge_step*.sh`
fusionne les shards d'un array. `launch_pipeline.sh` enchaîne tout
automatiquement en local (`--dependency=afterok`).

> **Note (2026-10-29) :** step4b existait auparavant en deux versions
> (`step4b_source_category.py`, approche "deux passes" classique, et
> `step4b_source_category_logit.py`, l'approche à probes logit calibrés).
> La version non-logit est obsolète depuis le passage à la version logit
> en production (2026-10-29) et a été supprimée le 2026-11-30 avec
> `sbatch_step4b_array.sh`/`sbatch_merge_step4b.sh` ; `launch_pipeline.sh`
> a été corrigé en conséquence pour pointer vers `sbatch_step4b_logit_array.sh`.

## Repository Structure

```
ACCOUNTABILITY_REPO/
├── requirements.txt
├── launch_pipeline.sh          # chains all SLURM steps end to end (backend local)
├── sbatch_download.sh / sbatch_download_yearly.sh / sbatch_download_merge_years.sh
├── sbatch_step2.sh
├── sbatch_step{3,4a,4b_logit,5,6}_array.sh         # backend local (8B)
├── sbatch_step{3,4a,4b_logit,5,6}_remote_test.sh    # backend distant (70B)
├── sbatch_merge_step{3,4a,4b_logit,5,6}.sh
├── sbatch_check_determinism.sh  # diagnostic : le backend distant est-il déterministe à temp=0 ?
├── scripts/                    # un script orchestrateur par étape + utilitaires manuels
├── src/                        # config, prompts (par backend), client LLM, taxonomie -- partagés
├── docs/gold_validation_runs.md  # comment lancer la pipeline uniquement sur les 400/800 lignes du gold
├── data/{raw,processed,external,output}/   # cache local de test -- PAS la source de vérité
│                                              (le corpus complet 2025, 25 790 lignes, vit sur le NAS,
│                                               voir "Le gold standard" ci-dessous)
├── _history/                   # historique des .bak_* de chaque fichier actif (hors Git, sans danger à ignorer)
└── notebooks/
```

Les sorties de chaque run (local comme distant) sont synchronisées depuis
CURNAGL vers le NAS (`ACCOUNTABILITY/output/`), pas stockées ici.

## Getting Started

### Prerequisites

- Python >= 3.12
- Access to the Swissdox API
- On the UNIL cluster : SLURM, le module `python/3.12.1`, et une partition GPU pour le backend local (le backend distant n'a besoin d'aucun GPU)

### Installation

```bash
git clone https://github.com/ksrmaxime/accountability.git
cd accountability
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Running on the UNIL cluster

```bash
bash launch_pipeline.sh              # pipeline local complet depuis le download
bash launch_pipeline.sh step3 /path/to/step2_clean.parquet   # reprise depuis une étape donnée

# Backend distant (70B, pas d'auto-chaînage complet pour l'instant -- une étape à la fois) :
sbatch sbatch_step3_remote_test.sh /path/to/step2_clean.parquet
# -> puis sbatch_step4a_remote_test.sh, sbatch_step4b_logit_remote_test.sh, etc. sur la sortie fusionnée précédente
```

### Download (Swissdox)

Le fonctionnement du download, des mots-clés (`src/keywords_list.py`) et de
l'identification des cibles à l'étape 2 (`src/target_taxonomy.py`,
`src/step2_targets.py`) est inchangé par rapport à la version précédente de
ce README -- voir les sections détaillées plus bas.

### Download (Swissdox)

The download works like the one in SWISSDOX_REPO:

- **Query keywords**: all of them live in `src/keywords_list.py`: departments
  and federal units (`FEDERAL_UNITS`), independent agencies
  (`INDEPENDENT_AGENCIES`), both current + OLD, and federal councillors
  (`COUNCILLORS`). Every German declension and every French case/accent
  variant is written out, since Swissdox is case- and accent-sensitive.
  Every term with an apostrophe is also sent with the other apostrophe (' / ’).
  Step 2 does **not** use these lists (it matches via `src/target_taxonomy.py`).
- **Single query**: `sbatch sbatch_download.sh` (period set by `START`/`END`
  at the top of the script). If a job dies after submitting, resume the same
  query without resubmitting it: `sbatch sbatch_download.sh <QUERY_ID>`
  (the id is printed as `[Swissdox] queryId=...` in the job's `.out`).
- **Long periods (recommended)**: `sbatch sbatch_download_yearly.sh 2000 2025`
  runs one Swissdox query per year, strictly one after another, in
  `data/input/download_years_chain<ID>/year_YYYY/`. After the last year,
  `sbatch_download_merge_years.sh` merges them (plus `articles_per_year.csv`).
  To resume after a failed year:
  `sbatch sbatch_download_yearly.sh <year> 2025 <chain dir>` (finished years are skipped).
- Transient Swissdox errors (429/5xx, network) are retried with backoff; a
  progress line is logged every 10 minutes while waiting.
- Output: `data/input/download_job<ID>/swissdox_articles_lead.{parquet,csv}`.
  `data/input/.last_download` then points to it and `sbatch_step2.sh` is
  submitted automatically.


### Step 2 (targets)

`scripts/step2_clean_targets.py`, rules in `src/step2_targets.py`. Same
keywords as the download (`src/keywords_list.py`) and same cleaning rules as
SWISSDOX_REPO's sentence cutting, but the output stays at article level
(sentences are only used to judge each match in its context):

- photo credits ("Name / VBS", "(Bild: ...)", "© ...") removed and captions
  skipped before matching; sentences > 1000 chars or with an HTML entity skipped;
- full names case-insensitive, abbreviations case-sensitive (only the listed
  spellings: "SECO"/"Seco", never "seco"), whole words, longest match first;
- `STEP2_IGNORED_KEYWORDS`: terms that cannot identify one target
  ("Generalsekretariat", "Staatssekretariat", army units, ...);
- `STEP2_ABBREV_RULES`: ambiguous abbreviations kept only in a matching
  sentence context (BAK Economics, BSV Bern, "Res publica", Washington DC, ...);
- `STEP2_DATE_RULES` / `STEP2_TRANSFER_DATES`: terms shared by two targets and
  targets that changed department/status (ETH domain DFI -> DEFR in 2013,
  METAS office -> institute in 2013, private insurance office DFJP -> DFF in 2003);
- councillors kept only during their term of office.

One row per unique (article_id, keyword). Existing targets keep their
historical `keyword` label (GOLD files join on it). Columns added in front:
`matched_alias` (most explicit alias found, reference form), `keyword_abbrev`,
`keyword_mentions`, `target_type`, `target_status` (current/OLD), `parent_dept`
(historical format, empty for agencies), `department` + `department_en`
(every type), `target_name_{fr,de,en}`, `target_abbrev_{fr,de,en}`.

Output: `data/processed/step2_job<ID>/` with `step2_clean.{parquet,csv}`,
`keywords_reference.csv` (one row per target: labels, department, names and
abbreviations FR/DE/EN, validity dates, context rules, every searched
spelling) and `step2_target_counts.csv`. `data/processed/.last_step2` points to
the parquet; step 3 is submitted automatically.

## Le gold standard

Le fichier de référence (`GOLD_ACCOUNTABILITY.csv`, maintenu dans le dossier
`CODES` qui contient ce repo, pas dans le repo lui-même) compte **800 lignes
annotées à la main**, construites en deux vagues de 400 (`gold_batch` 1-8
puis 9-16, 50 lignes par lot), tirées -- d'après la toute première note
d'analyse du projet, 28 septembre -- de façon **stratifiée, seed=42**, sur
le corpus complet de l'année 2025 (25 790 lignes, une ligne par paire
article+cible identifiée). Le script qui a fait ce tirage d'origine n'a pas
été retrouvé (recherché dans ce repo, dans `CODES` et dans `THESIS_REPO`) ;
seul ce résumé documenté subsiste.

**Attention** : la copie du corpus complet qui vivait dans ce repo
(`data/processed/step2_clean.parquet`) s'est révélée être une version plus
ancienne/réduite (9 364 lignes seulement) -- pas le bon fichier pour en
tirer de nouvelles lignes. Le corpus complet et à jour (25 790 lignes,
confirmé) a été retrouvé sur le NAS (`ACCOUNTABILITY/step2_clean.csv`) et
une copie canonique, clairement nommée, a été déposée dans `CODES` :
`step2_clean_FULL_CORPUS_2025_25790rows.parquet`.

### Extension du gold (+500 lignes, en attente d'annotation)

Pour tester si les prompts généralisent au-delà des 800 lignes déjà vues
(plutôt que d'être simplement sur-ajustés dessus), un nouveau lot de 500
lignes candidates a été tiré le 2026-11-30 :

- Script : `scripts/make_new_gold_batch.py` -- tirage aléatoire simple
  (sans stratification, sur décision explicite de Maxime), `seed=43`, hors
  des 800 lignes déjà gold (zéro chevauchement vérifié).
- Sortie : `CODES/GOLD_ACCOUNTABILITY_candidate_batch17-26.csv` -- 500
  lignes, `row_id` 801-1300, `gold_batch` 17-26, même structure de colonnes
  que `GOLD_ACCOUNTABILITY.csv`, colonnes de jugement vides.
- Prochaine étape : faire tourner la pipeline dessus pour obtenir les
  `_draft`/`_justification` (comme pour les 800 premières lignes), puis
  annoter à la main avant de fusionner dans le gold principal.

## État actuel (dernier run complet analysé : job21123168, backend distant 70B, 800 lignes)

Précision de notre pipeline par rapport au gold, sur les lignes où chaque
étape s'applique réellement (ex. step4b n'est évalué que sur les lignes que
notre propre step4a a classées SOURCED et que le gold a aussi annotées) :

| Étape | Lignes évaluées | Précision |
| --- | --- | --- |
| step3 (détection critique) | 800 | 88.6% (709/800) |
| step4a (attribution de source) | 93 | 82.8% (77/93) |
| step4b (catégorie de source) | 72 | 75.0% (54/72) |
| step5 (type de contenu) | 91 | 82.4% (75/91) |
| step6 (réponse administrative) | 92 | 82.6% (76/92) |

**Mise en garde méthodologique** : le backend distant (70B) s'est révélé
**non déterministe même à température 0** (77/97 `source_summary`
différents entre deux runs identiques, job21084261 vs job21085911) --
probablement un effet de continuous batching côté serveur. Une comparaison
sur un seul run porte donc un bruit réel ; ne pas sur-interpréter un écart
de quelques points entre deux runs successifs.

### Limites connues, non résolues à ce jour

- **Politician vs Administrative Unit of the State** reste la confusion la
  plus fréquente de step4b (~7-9 erreurs/run), sur des cas structurellement
  ambigus (ex. un responsable cantonal en fin de mandat, une syndique dans
  un article relevant d'un autre département qu'elle représente).
- **Incohérence du gold lui-même** sur la Délégation des finances du
  Parlement (Finanzdelegation) : annotée tantôt `Administrative Unit of the
  State`, tantôt `Politician`, pour la même entité -- confirmé sur
  plusieurs runs, jamais corrigé dans le gold à ce jour.
- La définition de **Civil Servant** n'exclut plus explicitement les
  anciens/retraités de la fonction publique (clause retirée le
  2026-11-30, volontairement, pour laisser le modèle trancher au cas par
  cas) -- or la définition de **General Public** mentionne toujours un
  "ancien employé de l'État" comme cas type. Tension documentée mais non
  résolue (chaque probe de catégorie étant indépendant, ça ne casse rien,
  mais ça reste à trancher un jour).
- La passe de **désambiguïsation** (pass 3bis, step4b) a été testée sur deux
  runs (6 corrigés / 9 cassés au total, légèrement négatif) et n'est plus
  utilisée depuis le 2026-11-30, bien que le code reste en place
  (`--disambiguation_margin_threshold`, désactivé par défaut à 0.0).
