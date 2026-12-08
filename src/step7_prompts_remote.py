# src/step7_prompts_remote.py
"""
STEP 7 -- response strategy typology (REMOTE-BACKEND-ONLY, no local/GPU
prompt fork exists yet -- see scripts/step7_response_strategy.py's own
docstring for why).

2026-12-08 -- new step, created at Maxime's request, running ONLY on rows
step 6 confirmed as having a response (admin_response == "YES"). Where
step 3-6 are all single-label (one YES/NO or one category word), this step
is MULTI-label: Maxime's typology (built from manually reading 91 real
justifications and cross-checking several representative cases against the
full article text) has 7 categories, and several can apply to the same
response at once (e.g. an entity can both minimize the problem AND announce
a corrective action in the same statement).

Design choice (logit-probing vs free-text), decided with Maxime: neither a
single A/B logit read (built for exactly ONE slot, would need 7 separate
forward passes -- one per category -- to cover a multi-label case, 7x the
API calls for no evidence yet that the extra calibration is needed) nor
unconstrained free-text (the existing pipeline's single-label parser can
safely take "whatever label is mentioned LAST in the text" as the answer --
see src/verify_utils.py's _find_label -- but that trick breaks down for
multi-label: a response can discuss/rule out a category in prose
without claiming it applies, e.g. "this is not denial, but rather..." would
false-positive match on a naive keyword scan). Instead: ONE generation call
per row, in a STRICT fixed-format output -- a short explanation, then
exactly one YES/NO line per category, in a fixed order, each on its own
line. This keeps the cost of a single-label step (one call/row) while
making the multi-label answer as deterministic to parse as a logit read,
because each category gets its own explicit line rather than being inferred
from free-form mentions. See scripts/step7_response_strategy.py's parser
for exactly how each line is read, with per-category (not all-or-nothing)
fallback if one line fails to parse.

No verify/pass-2 pass for v1 -- step 6 itself settled on single-pass after
TWO separate attempts at a verify pass both measured net-harmful there (see
scripts/step6_admin_response.py's docstring, 2026-10-13 and 2026-10-20
entries). Following that same lesson here rather than re-adding a pass 2
without evidence it is needed. A per-category logit-based validation pass
could be bolted on later (same two-pass pattern as step 3/4a) if a real
error review of this step's first production run shows specific categories
need it -- not before.

2026-12-08 (v2 taxonomy, before the first real run): Maxime revised the
typology from 7 to 9 categories, organised into 3 groups that are
EXPLANATORY ONLY (never classified themselves -- only the 9 leaf categories
get a YES/NO line):
  Defensive strategies   -- DENIAL, JUSTIFICATION, MINIMIZATION (unchanged
                             concepts, refined definitions/examples)
  Deflective strategies  -- RESPONSIBILITY_DEFLECTION (unchanged);
                             COUNTERATTACK (NEW -- challenging the critic's
                             credibility/motives instead of addressing the
                             substance); RESPONSE_DEFERRAL (replaces
                             PROCEDURAL_RESPONSE -- broadened beyond
                             administrative/judicial procedure to any
                             explicit postponement/decline to take a
                             substantive position)
  Accommodative strategies -- ACKNOWLEDGMENT (refined: now explicitly
                             "without necessarily accepting responsibility",
                             to distinguish it from the new category below);
                             ACCEPTANCE_OF_RESPONSIBILITY (NEW -- explicitly
                             owning fault/error, not just recognising a
                             problem exists); CORRECTIVE_ACTION (unchanged)
CATEGORIES below is the single source of truth for both the prompt's
checklist and scripts/step7_response_strategy.py's parser -- nothing else
needed updating for this revision.
"""
from __future__ import annotations
import pandas as pd

SYSTEM_PROMPT = """\
You are a media analysis assistant specialised in Swiss public affairs.
Your task is to analyse HOW a criticised entity responds to criticism
directed at it in a newspaper article -- not whether it responds (that was
already decided), but what response STRATEGY it uses.\
"""

# Canonical category order -- shared between the prompt (which lists them in
# this order) and the parser (which reads them in this order). Do not
# reorder without checking both this file and scripts/step7_response_strategy.py.
CATEGORIES = [
    "DENIAL",
    "JUSTIFICATION",
    "MINIMIZATION",
    "RESPONSIBILITY_DEFLECTION",
    "COUNTERATTACK",
    "RESPONSE_DEFERRAL",
    "ACKNOWLEDGMENT",
    "ACCEPTANCE_OF_RESPONSIBILITY",
    "CORRECTIVE_ACTION",
]

USER_TEMPLATE = """\
In the article below, "{keyword}" was criticised by {source}, and -- per a \
previous analysis -- "{keyword}" (or someone speaking on its behalf) responds \
to that criticism somewhere in the article.

ARTICLE:
{article_text}

Your task is to classify the response STRATEGY "{keyword}" uses, according to \
the 9 categories below (grouped into 3 families purely to help you reason -- \
you only ever answer per CATEGORY, never per family). Several categories can \
apply at the same time to the same response -- read all 9 definitions before \
answering, and check each one independently against the response.

== Defensive strategies (family, not itself a category) ==

1. DENIAL -- "{keyword}" explicitly rejects or disputes the factual accuracy \
of the criticism, claiming that the criticised event, behaviour, or failure \
did not occur or is based on incorrect information.
Example: the minister rejects allegations that they deliberately delayed \
international negotiations, stating that these accusations are false.

2. JUSTIFICATION -- "{keyword}" defends the appropriateness, legitimacy, \
necessity, or legality of the criticised action or decision, providing \
arguments explaining why its conduct was reasonable or warranted under the \
circumstances.
Example: the agency justifies awarding a contract without a competitive \
tender on the grounds of technical compatibility with existing infrastructure.

3. MINIMIZATION -- "{keyword}" downplays the severity, magnitude, frequency, \
or consequences of the criticised issue, presenting it as less significant or \
damaging than suggested by the criticism.
Example: the agency emphasizes that the controversial administrative \
practice was used in less than one percent of cases.

== Deflective strategies (family, not itself a category) ==

4. RESPONSIBILITY_DEFLECTION -- "{keyword}" attributes responsibility for the \
criticised issue, partially or entirely, to other actors, previous decisions, \
institutional constraints, or external circumstances beyond its control.
Example: the agency attributes procurement delays to external suppliers and \
international geopolitical developments.

5. COUNTERATTACK -- "{keyword}" challenges the credibility, competence, \
integrity, impartiality, or motives of the actor responsible for the \
criticism, redirecting attention toward the critic rather than the \
criticised issue itself.
Example: the agency questions the reliability of an oversight body's \
assessment by highlighting inconsistencies with its previous reports.

6. RESPONSE_DEFERRAL -- "{keyword}" explicitly postpones, withholds, or \
declines to provide a substantive position on the criticism, potentially \
invoking ongoing proceedings, pending investigations, or insufficient \
information.
Example: the department declines to comment on the allegations until the \
ongoing judicial proceedings have been concluded.

== Accommodative strategies (family, not itself a category) ==

7. ACKNOWLEDGMENT -- "{keyword}" explicitly recognises the existence or \
validity of a problem, shortcoming, or failure raised by the criticism, \
WITHOUT necessarily accepting responsibility or committing to corrective \
measures (see ACCEPTANCE_OF_RESPONSIBILITY below for that distinct case).
Example: the minister acknowledges that the department faces significant \
operational challenges and that the current situation is unsatisfactory.

8. ACCEPTANCE_OF_RESPONSIBILITY -- "{keyword}" explicitly acknowledges its \
OWN responsibility, fault, error, or contribution to the criticised issue, \
recognising that its actions, decisions, or omissions contributed to the \
problem -- stronger than merely recognising a problem exists (ACKNOWLEDGMENT \
above): here "{keyword}" owns its part in causing it.
Example: the head of the agency admits that the financial reserves for a \
procurement project were estimated too optimistically.

9. CORRECTIVE_ACTION -- "{keyword}" announces, commits to, undertakes, or \
reports specific measures intended to investigate, resolve, mitigate, or \
prevent the recurrence of the criticised issue.
Example: the agency announces a formal consultation to revise a \
controversial administrative directive.

A response can be BOTH an ACKNOWLEDGMENT and an ACCEPTANCE_OF_RESPONSIBILITY \
(recognising a problem AND owning fault for it), just one of the two, or \
neither -- judge each independently against its own definition above.

First, in one or two sentences, briefly explain which strategy or strategies \
"{keyword}" uses and why, based solely on the article.
Then, on its own new line for EACH of the 9 categories below, in this exact \
order, answer with the category name followed by YES or NO -- YES if that \
strategy applies to this response, NO if it does not. A response can match \
several categories: do not treat them as mutually exclusive.

DENIAL: YES or NO
JUSTIFICATION: YES or NO
MINIMIZATION: YES or NO
RESPONSIBILITY_DEFLECTION: YES or NO
COUNTERATTACK: YES or NO
RESPONSE_DEFERRAL: YES or NO
ACKNOWLEDGMENT: YES or NO
ACCEPTANCE_OF_RESPONSIBILITY: YES or NO
CORRECTIVE_ACTION: YES or NO\
"""

# step 4b source_category -> natural-language phrase, same convention as
# src/step6_prompts_remote.py's _source_phrase (kept in sync by hand, not
# imported, to avoid a cross-step dependency for one small helper).
_CATEGORY_PHRASES = {
    "Interest Group": "an interest group",
    "Civil Servant": "a civil servant",
    "General Public": "a member of the general public",
    "Politician": "a politician",
    "Administrative Unit of the State": "another administrative unit of the state",
    "Other": "an external actor",
}


def _source_phrase(row: pd.Series) -> str:
    attribution = row.get("source_attribution", pd.NA)
    attribution = "" if pd.isna(attribution) else str(attribution).strip().upper()

    if attribution == "JOURNALIST":
        return "the journalist"

    if attribution == "SOURCED":
        category = row.get("source_category", pd.NA)
        category = "" if pd.isna(category) else str(category).strip()
        return _CATEGORY_PHRASES.get(category, "an unspecified source")

    return "an unspecified source"


def build_user_prompt(row: pd.Series, text_col: str) -> str:
    alias = row.get("matched_alias", None)
    keyword = str(alias if pd.notna(alias) and str(alias).strip() else row.get("keyword", "")).strip()
    article_text = "" if pd.isna(row[text_col]) else str(row[text_col]).strip()
    source = _source_phrase(row)
    return USER_TEMPLATE.format(keyword=keyword, article_text=article_text, source=source)
