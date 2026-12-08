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
    "RESPONSIBILITY_DEFLECTION",
    "MINIMIZATION",
    "ACKNOWLEDGMENT",
    "CORRECTIVE_ACTION",
    "PROCEDURAL_RESPONSE",
]

USER_TEMPLATE = """\
In the article below, "{keyword}" was criticised by {source}, and -- per a \
previous analysis -- "{keyword}" (or someone speaking on its behalf) responds \
to that criticism somewhere in the article.

ARTICLE:
{article_text}

Your task is to classify the response STRATEGY "{keyword}" uses, according to \
the 7 categories below. Several categories can apply at the same time to the \
same response -- read all 7 definitions before answering, and check each one \
independently against the response.

1. DENIAL -- "{keyword}" disputes the truth, validity, or legitimacy of the \
criticism itself, treating the reproach as unfounded.
Example: a minister categorically rejects accusations that he personally \
delayed a trade agreement, calling them false.

2. JUSTIFICATION -- "{keyword}" does not necessarily deny the facts, but \
defends the relevance, legitimacy, or rationality of its decision or action, \
explaining why it was the right thing to do.
Example: an agency defends a contested decision by explaining it rests on \
feasibility considerations rather than political or economic motives.

3. RESPONSIBILITY_DEFLECTION -- "{keyword}" attributes all or part of the \
responsibility for the problem to other actors, institutional constraints, \
or external circumstances.
Example: an agency blames project delays on its suppliers, a pandemic, and \
an unrelated international conflict.

4. MINIMIZATION -- "{keyword}" does not necessarily dispute that a problem \
exists, but seeks to reduce its perceived seriousness, scale, or consequences.
Example: a minister describes serious difficulties in several IT projects as \
not being so dramatic after all.

5. ACKNOWLEDGMENT -- "{keyword}" explicitly recognises the existence of a \
problem, shortcoming, or mistake, without necessarily announcing a concrete \
solution.
Example: a minister acknowledges that the challenges facing her department \
are significant and that the situation is not satisfactory.

6. CORRECTIVE_ACTION -- "{keyword}" announces, promises, or presents concrete \
measures intended to resolve the problem behind the criticism.
Example: following controversy over recording people's skin colour, an \
agency announces a formal consultation to revise its internal directive.

7. PROCEDURAL_RESPONSE -- "{keyword}" responds to the request without really \
taking a position on the substance of the criticism, instead referring to an \
administrative or judicial procedure, or to a decision still pending.
Example: an office confirms it is aware of a legal appeal but declines to \
comment publicly while the procedure is ongoing.

First, in one or two sentences, briefly explain which strategy or strategies \
"{keyword}" uses and why, based solely on the article.
Then, on its own new line for EACH of the 7 categories below, in this exact \
order, answer with the category name followed by YES or NO -- YES if that \
strategy applies to this response, NO if it does not. A response can match \
several categories: do not treat them as mutually exclusive.

DENIAL: YES or NO
JUSTIFICATION: YES or NO
RESPONSIBILITY_DEFLECTION: YES or NO
MINIMIZATION: YES or NO
ACKNOWLEDGMENT: YES or NO
CORRECTIVE_ACTION: YES or NO
PROCEDURAL_RESPONSE: YES or NO\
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
