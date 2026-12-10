# src/step6_prompts.py
"""
STEP 6 — admin response: does the target respond to the criticism directed
at it?

Ported from the legacy run7 stage with the SYSTEM_PROMPT wording untouched.
The USER_TEMPLATE's final two instructions were reordered (justification
now comes before the YES/NO answer instead of after) for consistency with
steps 3, 4a, 4b and 5, which all now use the same "justification first"
pattern — the sentence-level wording of both instructions is otherwise
unchanged. The other real change is how the `{source}` slot is filled: the
legacy pipeline had a free-text
`critic_answer_final` column (an open-ended "who criticizes?" answer,
arbitrated/validated through run4arbitre + run5). That column does not exist
in this pipeline — it has been replaced by step 4a's binary
SOURCED/JOURNALIST call and step 4b's 6-way source_category. `_source_phrase`
below turns those two columns back into a short natural-language phrase to
slot into the original sentence ("... is criticised by {source}."), so the
prompt text itself is identical to before.

2026-09-29 update: a 400-row gold-standard comparison found this the
weakest field of the whole pipeline across two separate runs (~19% recall,
unchanged despite unrelated fixes elsewhere). Reading the model's own
justifications on the missed cases showed a consistent pattern: it only
recognised a "response" when "{keyword}" itself spoke, immediately after
the reproach, in words explicitly framed as a reply. It missed responses
delivered by an official spokesperson or a subordinate service acting on
"{keyword}"'s behalf, implicit defenses/justifications of the disputed
decision that never use "response to criticism" phrasing, and responses
that appear elsewhere in a long article rather than right next to the
criticism. USER_TEMPLATE was expanded to define "response" more broadly
along those three lines and to tell the model explicitly to read the whole
article rather than just the vicinity of the reproach. No other prompt in
this file was touched.

2026-10-07 update: despite the above, a fresh 400-row gold comparison
(job65468999 chain) still found this the weakest of steps 4a/5/6 (62.3%),
with 25 of 29 errors all missed YES cases, and nearly every justification
using the same "no direct response" wording -- the model still seems to be
looking for something stronger than what often counts. The qualifying
clause is widened again: acknowledging the problem, promising to fix or
review it, or minimizing its importance now explicitly count as a response,
alongside the explanation/justification/defense already covered. The
exclusion clause is also widened to rule out the opposite failure seen in
this round's 4 false positives: the article merely reporting that
"{keyword}" acted, changed course, or came under pressure is explicitly NOT
a response unless "{keyword}" (or its spokesperson) actually said something
about it. Given this field was already broadened once before with no
measured gain, this change should be checked against the next run rather
than assumed to fix it -- see also the separate, not-yet-done review of
whether the GOLD labels for this field are themselves reliable.

2026-10-20 update: added `strip_negative_boilerplate()`. Reading pass 1's
own justifications (both correct and incorrect) shows it almost always
opens -- or, less often, inserts mid-paragraph -- the same reflexive
sentence ("The article does not contain a direct statement/response from
X...") regardless of its own final answer: present verbatim on genuine NO
rows, on rows where pass 1 itself is wrong, AND on some rows that are
correctly YES because the real (indirect) response is only described
afterwards. Since pass 2 reads only the justification text, this sentence
is pure noise for it at best and a NO-biasing distraction at worst (see
the dated entries below for the 2026-10-13 removal this caused). The
function strips that one sentence, wherever it occurs, before the text
reaches pass 2 -- see scripts/step6_admin_response.py for how the
empty-after-stripping case is then handled (pass 1's own draft label is
kept as final and pass 2 is skipped for that row -- there is nothing left
to adjudicate, so neither YES nor NO would be a principled choice to force).

2026-10-12 update: on the corrected 800-row gold (job65610203), step 6 is
still the pipeline's weakest field (recall 42.7%), and 58% of its false
negatives are pass-1-correct YES answers flipped to NO by pass 2 -- the
same cross-cutting pattern confirmed in step 4a the same day. The root
cause here is sharper: VERIFY_USER_TEMPLATE never restated what counts as
a "response" at all, unlike USER_TEMPLATE above -- pass 2 was deciding
YES/NO on a bare justification with none of the broadened definition
(spokesperson statements, indirect/third-person defenses, minimization,
etc.) that pass 1 uses. VERIFY_USER_TEMPLATE now restates that same
definition and, as in step 4a above, asks pass 2 to first quote the
specific words/acts it is treating as a response (or "none") before
answering. VERIFY_MAX_NEW_TOKENS was raised from 8 to 40 in
sbatch_step6_array.sh for the same reason as step 4a.

2026-10-20 update: reading the full article text (not just the
justifications) behind 16 of step 6's errors on job66237092 found the
single dominant pattern was NOT a judgment call but a sourcing mistake:
7 of the 16 involve a statement from an office, spokesperson, or minister
rather than "{keyword}" by name, and pass 1 gets the organisational link
wrong in both directions -- missing a real response because it doesn't
connect a named office back to "{keyword}" (e.g. its own justification
quotes "the reasons given by Astra" and then concludes there is "no
response from Rösti or his office" in the very next sentence, even though
the article states two sentences earlier that Astra is "von Bundesrat
Albert Rösti"), and crediting a response that was never "{keyword}"'s
in the first place (a cantonal official's statement wrongly read as
belonging to the federal DDPS). In every one of those 7 cases the article
itself states the link (or explicitly marks it as absent, e.g. "kantonal")
in the same or a nearby sentence -- this is a reading/tracking failure,
not a case of pass 1 lacking outside knowledge of how Swiss administration
is organised. USER_TEMPLATE now adds an explicit instruction to decide
that link from what the article itself says, never from assumed general
knowledge, and to treat an explicit mismatch (a different canton, country,
or unrelated body) as disqualifying even under a similar-sounding title.
This does not address the other three error kinds found in the same
review (crediting a statement that criticizes a third party rather than
defending "{keyword}"; mistaking a third-party claim about "{keyword}" for
a statement by "{keyword}"; reading a sanction or order to redo work as
if it were "{keyword}"'s own response) -- each was one isolated case, left
for a later pass.
"""
from __future__ import annotations
import pandas as pd

SYSTEM_PROMPT = """\
You are a media analysis assistant specialised in Swiss public affairs.
Your task is to determine whether, in a newspaper article, the entity being
criticised responds to the criticism/reproach directed at them.\
"""

USER_TEMPLATE = """\
In the article below, "{keyword}" is criticised by {source}.

ARTICLE:
{article_text}

Your task is to determine whether, in the article, "{keyword}" gives a response \
to the reproach addressed to them.

Count as a response: a direct statement from "{keyword}" itself; a statement given on its behalf by an official spokesperson, a subordinate service, or a unit acting under its authority (for example, a specialised office responding in the name of the department it belongs to); or any explanation, justification, defense, acknowledgment of the problem, promise to fix or review it, or attempt to minimize its importance, regarding the decision or situation being criticized -- even if that statement is brief, general, or not explicitly framed as a reply to the criticism. The response may appear anywhere in the article, not only right after the criticism -- read the whole article before answering.

When such a response comes from an office, spokesperson, or minister rather than "{keyword}" by name, decide whether that speaker counts for "{keyword}" using only what the article itself states -- look for an explicit link written in the text (for example, "Bundesamt X von Bundesrat {keyword}", "{keyword}'s department/office", or a shared ministry named earlier in the article), not your own assumptions about how an administration is organised. If the article instead marks the speaker as belonging to a different level or place (a canton, a different country, an unrelated body) even under a similar-sounding title, that speaker's statement does not count for "{keyword}".

Do not count a response as present just because "{keyword}" is quoted or mentioned elsewhere on an unrelated matter, because another party unconnected to it comments on the criticism, or because the article merely reports that "{keyword}" took some action, changed course, or came under pressure, without "{keyword}" (or its spokesperson) actually saying anything about it.

First, in one sentence, briefly justify your answer based solely on the article.
Then, on a new line, answer with exactly one word: YES or NO.\
"""

# step 4b source_category -> natural-language phrase, in the register of the
# original free-text critic_answer_final values it replaces.
_CATEGORY_PHRASES = {
    "Interest Group": "an interest group",
    "Civil Servant": "a civil servant",
    "General Public": "a member of the general public",
    "Politician": "a politician",
    "Administrative Unit of the State": "another administrative unit of the state",
    "Other": "an external actor",
}


def _source_phrase(row: pd.Series, force_unspecified: bool = False) -> str:
    # 2026-12-10 -- force_unspecified added for the step-reordering
    # feasibility test (see scripts/step6_admin_response.py's
    # --ablate_source): Maxime wants to know, before committing any engineering
    # time to reordering the pipeline to step3 -> step6 -> step7 -> step4a ->
    # step4b -> step5 (to get admin_response==YES rows through step7 sooner on
    # the 25-year run), how much it costs him that step4a/4b would not have
    # run yet -- i.e. this phrase would ALWAYS fall through to "an unspecified
    # source" below instead of the real one. force_unspecified=True simulates
    # exactly that, on demand, without having to actually reorder anything.
    # Default is False, so normal behaviour (and every existing caller) is
    # byte-for-byte unaffected.
    if force_unspecified:
        return "an unspecified source"

    attribution = row.get("source_attribution", pd.NA)
    attribution = "" if pd.isna(attribution) else str(attribution).strip().upper()

    if attribution == "JOURNALIST":
        return "the journalist"

    if attribution == "SOURCED":
        category = row.get("source_category", pd.NA)
        category = "" if pd.isna(category) else str(category).strip()
        return _CATEGORY_PHRASES.get(category, "an unspecified source")

    # source_attribution missing/unparsed (should not normally happen since
    # step 4a covers every keyword_answer == "YES" row) -> fall back exactly
    # like the legacy code did when critic_answer_final was NA.
    return "an unspecified source"


def build_user_prompt(row: pd.Series, text_col: str, force_unspecified_source: bool = False) -> str:
    alias = row.get("matched_alias", None)
    keyword = str(alias if pd.notna(alias) and str(alias).strip() else row.get("keyword", "")).strip()
    article_text = "" if pd.isna(row[text_col]) else str(row[text_col]).strip()
    source = _source_phrase(row, force_unspecified=force_unspecified_source)
    return USER_TEMPLATE.format(keyword=keyword, article_text=article_text, source=source)


# --- Pass 2 (verify): classify the pass-1 justification alone, without the
# article. See src/verify_utils.py for why this second pass exists. ---

VERIFY_SYSTEM_PROMPT = """\
You are a media analysis assistant. Another analyst has already read a
newspaper article and written a short explanation of whether a specific
target responds to a criticism directed at it. You are not shown the
article itself -- your only task is to read that explanation and decide
which final answer it supports.\
"""

VERIFY_USER_TEMPLATE = """\
The question was: does "{keyword}" give a response to the criticism/reproach directed at them? Count as a response: a direct statement from "{keyword}" itself; a statement made on its behalf by a spokesperson or a subordinate unit acting under its authority; or any explanation, justification, defense, acknowledgment of the problem, promise to fix or review it, or attempt to minimize it, regarding the decision or situation being criticized -- even if brief, general, indirect, or narrated in the third person.

Here is the explanation given by the other analyst:
"{justification}"

First, quote the specific words or acts in this explanation that constitute \
such a response, if any -- answer "none" if there is none.
Then, on a new line, answer with exactly one word: YES or NO.\
"""


import re

_NEGATIVE_BOILERPLATE_RE = re.compile(
    r"does not (contain|provide)\b.{0,80}?\b(direct (statement|response)|"
    r"response or acknowledgment|acknowledgment)\b"
    r"|there is no\b.{0,60}?\b(direct )?(response|statement|acknowledgment)\b",
    re.IGNORECASE,
)


def strip_negative_boilerplate(text) -> str:
    """Remove the reflexive 'no direct response/statement' sentence(s) that
    pass 1 tends to write regardless of its own final answer (see the
    2026-10-20 docstring entry above), wherever in the text they occur --
    not just at the start. Returns "" if nothing substantive remains."""
    if text is None or (isinstance(text, float) and pd.isna(text)) or not str(text).strip():
        return ""
    sentences = re.split(r'(?<=[.!?])\s+', str(text).strip())
    kept = [s for s in sentences if not _NEGATIVE_BOILERPLATE_RE.search(s)]
    return " ".join(kept).strip()


def build_verify_prompt(row: pd.Series, justification_col: str) -> str:
    alias = row.get("matched_alias", None)
    keyword = str(alias if pd.notna(alias) and str(alias).strip() else row.get("keyword", "")).strip()
    justification = "" if pd.isna(row[justification_col]) else str(row[justification_col]).strip()
    return VERIFY_USER_TEMPLATE.format(keyword=keyword, justification=justification)
