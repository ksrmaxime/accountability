# src/step4b_logit_prompts.py
"""
STEP 4b — logit-probing redesign (2026-10-26+).

2026-10-26 "summarize-then-probe" addition: job66603355 (direct-article
logit-probing on all 800 rows) came back at 49.3% accuracy on the gold
population -- flat/slightly below the old 3-pass design's 52.9%, with a
very low mean winning margin (0.088, median 0.070) suggesting the 6
binary questions were picking up a lot of article noise rather than a
clean signal. The user's hypothesis: reading the full, often long and
multi-topic article directly for each of the 12 (category x order)
binary probes is noisy -- a short, targeted summary of just "what is
{keyword} criticized for, and by whom" would give pass 2's probes a much
cleaner, shorter signal to work from.

This adds a PRE-PASS (SUMMARY_TEMPLATE / build_summary_prompt): a plain
generation step (unlike pass 2, this one DOES generate text -- there is
no fixed answer set to read logits for) that reads the full article once
and produces a 2-4 sentence factual summary of the criticism and its
source, explicitly asked NOT to classify the source into a category
itself (to avoid anchoring pass 2 on a premature label, same anti-
anchoring rationale as the old pass 2's bare-category-only design).
Pass 2's 6 binary questions then read THIS SUMMARY instead of the raw
article -- build_question_prompt/build_calibration_prompt are unchanged
in their signature (still just take whatever text is in `text_col`), the
caller (scripts/step4b_source_category_logit.py) simply points them at
the new `source_summary` column instead of the raw article column. The
only prompt-level change needed here is `context_label`: the question
template said "ARTICLE" throughout, which would be misleading once what
follows is a summary, not the article itself -- made a parameter instead
of a hardcoded string, defaulting to "ARTICLE" so the original
direct-article flow (job66603355) is unaffected if anyone re-runs it for
comparison.

Replaces the generation-based 3-pass design (src/step4b_prompts.py,
scripts/step4b_source_category.py) with a different architecture
entirely, proposed by the user based on a method that worked well on a
separate task: instead of asking the model to GENERATE a category label
(risking it defaulting to one or two over-used categories when faced with
a 6-way choice, and anchoring on whatever actor it names first), ask 6
independent YES/NO questions -- one per category -- and read the answer
directly off the model's next-token logits rather than generating text.

For article a and category c, this gives a calibrated probability
p_corrected(a, c) that "the criticism of {keyword} in this article comes
from {c}". The final answer is simply argmax_c p_corrected(a, c).

Three ideas make this work (see src/step4b_logit_utils.py for the math):

1. One forward pass, not generation. The model's response is never
   sampled; we read the raw logits at the position where the answer
   letter would go, restrict to just the candidate letters (A/B), and
   softmax over those two. This can't produce a malformed or missing
   answer the way free-text generation can, and costs one forward pass
   instead of a multi-token decode loop.

2. Order-swap averaging. A model can have an intrinsic preference for
   the letter "A" or "B" independent of content. Every question is
   therefore asked twice -- once with A=Yes/B=No, once with A=No/B=Yes --
   and the two P(yes) readings are averaged. See build_question_prompt's
   `order` parameter.

3. Context-free calibration (Zhao et al. 2021, "Calibrate Before Use").
   Each of the 6 category questions has its own intrinsic yes-bias
   independent of any article (a broader category like "Politician" may
   just sound more plausible by default than "Civil Servant"). This is
   measured ONCE per category -- not per row -- by asking the exact same
   question with the article replaced by "N/A" and the target replaced by
   a neutral placeholder (build_calibration_prompt), then removed from
   every row's reading in logit space. See step4b_logit_utils.calibrate.

Known limitation (flagged by the user's own reference doc): the "empty
article" approximation can under/over-correct a category whose true
definition is itself about ABSENCE of a named actor -- here, "Other" --
since an empty article resembles a vague/unnamed-source article by
construction. Worth watching in the per-category QA, same as the
reference doc's own "no mechanism" caveat.

2026-10-27 "validate-and-correct" addition: a diagnostic read of
job66608678's 69-row population found that swapping every WRONG row to
pass 2's own runner-up category (2nd-highest calibrated probability)
would recover 14 of 26 errors (62.3% -> 82.6% ceiling) -- but a blind,
margin-based swap ("low confidence -> take runner-up") only pays off in
a narrow band (<=0.05 margin: +3 net) and turns net NEGATIVE beyond
~0.10, because plenty of CORRECT rows also sit at thin margins. Several
of the recoverable errors are also NOT low-margin at all (Albert Rosti:
p1=0.97 and still wrong) -- pass 2's 6 independent yes/no questions can
each be confidently swayed by locally-strong but not-actually-decisive
textual signal (lots of generic citizen language drowning out one
specific named politician, say), a failure mode a margin threshold
cannot see by construction. Pass 3 below asks a genuinely different
question to catch exactly these: not "which of 6 categories fits best"
but "pass 2 concluded category Y -- true or false", in ONE holistic
read of the same summary, instead of 6 independent isolated ones. Where
pass 3 says false, the row falls back to pass 2's own runner-up rather
than a 3rd fresh guess. Deliberately NOT the same shape as the old
3-pass design's draft/verify/force/reclassify machinery (abandoned in
favour of logit-probing on 2026-10-26): this is a single calibrated
logit read, same machinery as pass 2 itself (one forward pass,
order-swap averaging, context-free calibration), not a generation step.

Category definitions below are adapted from src/step4b_prompts.py's
SYSTEM_PROMPT (same six categories, same underlying "in whose name are
they speaking" test), but rewritten as STANDALONE paragraphs: the old
"ordered decision procedure, stop at first match" framing doesn't apply
here, since every category is now asked about independently and
symmetrically rather than checked in sequence.

2026-10-26 "boundary sharpening" addition: job66603934 (summarize-then-
probe) reached 65.2% accuracy (vs 49.3% for direct-article logit-probing
and 52.9% for the 3-pass design) -- a real jump, with mean margin up from
0.088 to 0.298. A row-by-row read of its 24 errors against their
source_summary text showed that roughly half of them were genuine
PASS-2 misclassifications (the summary already contained the correct,
unambiguous signal) rather than the summary itself having picked the
wrong source -- the latter is a pass-1/gold-adaptation question, left
alone here. Three concrete, recurring boundary bugs accounted for most
of the pass-2 misses, each now addressed by a targeted edit below
(definitions/examples only, no change to the overall architecture or to
SUMMARY_TEMPLATE):

 (a) 'Other' was being predicted even when the summary named a specific
     person, group, or outlet as the critic -- directly contradicting
     Other's own "vague or unnamed source" definition (6/24 errors, e.g.
     a named economist, a named activist, a named media outlet). Fix:
     Other's definition now explicitly forbids this, and media/press is
     added to Interest Group's list of organized-entity types.
 (b) An elected official or appointed civil servant explaining/
     defending their own actions "in an official capacity" was
     repeatedly read as 'Administrative Unit of the State', when the
     correct category (Politician / Civil Servant) requires only that
     the article does NOT present it as a formal, collective
     institutional statement (~5/24 errors). Fix: added an explicit
     tie-break to all three of these categories' definitions.
 (c) A company executive discussing policy (UBS's CEO on bank capital
     rules) was read as 'Politician' -- a clean, confident
     misclassification despite an unambiguous summary. Fix: Politician's
     definition now explicitly excludes business executives (routed to
     Interest Group instead), reinforced with a matching canonical
     example.

Also scoped 'Politician' to Swiss office-holders only (a foreign head of
state/minister does not qualify -- see the new narrow clause in
'Other'), and added "political commentator/analyst" to General Public's
definition and examples, after a named independent analyst was
misclassified as Other. Deliberately NOT touched: SUMMARY_TEMPLATE
itself, and the handful of errors traced to the summary locking onto a
different (but real) critic than the one gold used -- those are being
evaluated for a gold-label adaptation instead, since the logit-probing
read of the summary was correct in those cases.

2026-10-28 "pass-3 examples" addition: job66621913/66621911 (first run
after fixing GPU-generation nondeterminism in src/client.py -- see that
file's own changelog) gave two independently-run, byte-identical outputs,
finally making this pipeline's numbers trustworthy run-to-run. Under this
clean signal, pass 2 ALONE reached 69.6% (its best score yet), but pass 3
made it WORSE (62.3%): 21 rejections, only 6 genuine fixes against 11
correct answers broken. A row-by-row read of all 23 affected rows'
source_summary text (the same methodology used for the 2026-10-26
boundary-sharpening diagnosis) found that in most of them -- both the 11
broken and a good share of the 12 missed -- the summary ALREADY stated
everything needed to apply a boundary rule this file had already written
(e.g. a named foreign head of state -> 'Other'; a named media outlet ->
'Interest Group'; a CEO speaking "personally" -> 'Interest Group' via its
business-executive clause; an elected official's "official capacity"
phrasing -> 'Politician' takes priority per the tie-break rule). Pass 2
applied these correctly on the first read; pass 3, reading the identical
definition text a second time, did not. The one structural difference
between the two prompts: pass 2's QUESTION_TEMPLATE has always included 2
"yes" + 5 contrastive "no, this is actually category Y" CANONICAL_EXAMPLES
per category; VALIDATION_QUESTION_TEMPLATE had none. Giving pass 3 the
SAME examples (see _build_validation_prompt below) is a prompt fix, not an
information-source fix -- it still reads source_summary, not the raw
article. (Only one of the 23 rows looked like a genuine information gap
recoverable from the full article -- fedpol/Mario Fehr, whose elected
cantonal-executive title was compressed into generic "director of the
security department" wording by the summary pre-pass; several others
looked like inherent multi-source ambiguity or candidates for gold-label
adaptation rather than anything fixable by re-reading more text. Full-
article validation was therefore NOT pursued this round.)

2026-10-28b "pass-3 Interest Group reminder" addition: job66666813 (first
run with the pass-3 canonical examples above) was still net-negative, and
a row-by-row read of its 6 "broken" rows (pass 2 correct, pass 3 wrongly
rejected) found something much more specific than the 2026-10-28 fix
addressed: ALL 6 had gold == 'Interest Group' -- 6 of the 16 rows where
pass 2 correctly said 'Interest Group' (37.5%), far above any other
category's rejection rate. Of those 6, 3 share one exact pattern already
covered by this category's own definition and its 2nd canonical "yes"
example (a business executive/investor speaking in a "personal capacity"
about economic/financial/regulatory policy): Karin Keller-Sutter/Sergio
Ermotti (UBS CEO), Karin Keller-Sutter/Lars Forberg (Cevian Capital
investor), Beat Jans/Andy Yen (Proton CEO) -- p_true 0.281/0.295/0.499,
all just under the 0.5 threshold despite being near-verbatim matches to
the existing canonical example. A 4th (Martin Pfister/pro-Palestinian
activists, p_true=0.377) is the definition's OTHER explicit inclusion --
an informal advocacy/protest group acting as a collective -- rejected
even though the summary described several activists acting together. A
5th (OSAV-BLV, p_true=0.321) is a media outlet (SRF) criticizing a
government agency's decision -- already covered by "media outlet... "
in the definition, but possibly conflated with the decision's own topic
being a government body. (The 6th, OFEV-BAFU/Benedict Probst, reads as a
genuine summary-compression/gold-adaptation question rather than a
definition gap -- left alone, consistent with the 2026-10-28 diagnosis's
own distinction between reasoning failures and information gaps.)

Pass 2 reads all of these correctly on the first pass; only pass 3,
holding one specific claimed category in mind while re-reading the
identical definition text, under-applies these particular clauses more
than any other category's. Rather than edit CATEGORY_DEFINITION /
CANONICAL_EXAMPLES (shared with pass 2, which is not broken here), this
adds a pass-3-ONLY, per-category reminder (VALIDATION_REMINDER, empty for
every category except 'Interest Group' for now) inserted into
VALIDATION_QUESTION_TEMPLATE right after the definition -- a targeted,
auditable patch scoped to the one category and the one pipeline step
where the evidence actually showed a problem.

2026-12-07 "boundary-case rewrite ported from the 70B remote prompt" --
CATEGORY_DEFINITION, CANONICAL_EXAMPLES, SUMMARY_TEMPLATE and
VALIDATION_REMINDER wholesale-replaced with the current state of
src/step4b_logit_prompts_remote.py (its 2026-11-26 "clean rewrite from
scratch" through its 2026-11-30b "own institution vs. unrelated topic"
entries), at Maxime's explicit request: having run this step on
Apertus-v1.5-70B (remote/litellm) for a while as a beta test, he judged
the remote file's rewritten Administrative Unit of the State / Politician
/ Interest Group / Civil Servant / General Public boundary definitions
better than this file's own (the personal-vs-institutional test for
Administrative Unit/Civil Servant, parties/factions/nicknames never being
Interest Group, Civil Servant turning on topical connection to one's own
institution rather than current-vs-former employment, etc. -- see that
file's own docstring, 2026-11-26 through 2026-11-30b entries, for the
full tuning history and the job-by-job evidence behind each change) and
asked for them to replace this file's own wording outright rather than
being re-derived independently for the 8B model. VALIDATION_REMINDER is
now empty ({}) here too, for the same reason it is empty in the remote
file: the Interest Group clauses it used to restate are now stated
directly in CATEGORY_DEFINITION's own "Interest Group" entry.

Deliberately NOT ported: the remote file's DISAMBIGUATION_QUESTION_TEMPLATE
/ build_disambiguation_prompt / _build_disambiguation_prompt /
build_disambiguation_calibration_prompt block (a later addition for a 4th,
head-to-head pass on close-margin toss-up rows) -- a separate, structural
pass-4 feature that scripts/step4b_source_category_logit.py's remote path
uses, not a wording fix, and out of scope of what Maxime asked for here.
QUESTION_TEMPLATE, VALIDATION_QUESTION_TEMPLATE, LETTERS,
CALIBRATION_KEYWORD/ARTICLE, DEFAULT_CONTEXT_LABEL and every build_*/
letters_for_order function are untouched -- already byte-identical to the
remote file before this change, confirmed by diff.
"""
from __future__ import annotations

import pandas as pd

from src.step4b_prompts import CATEGORY_PHRASE  # reuse the exact same phrasing

CATEGORIES = [
    "Administrative Unit of the State",
    "Politician",
    "Interest Group",
    "Civil Servant",
    "General Public",
    "Other",
]

CATEGORY_DEFINITION = {
    "Administrative Unit of the State": (
        "The source is a state administrative body -- a federal, cantonal, or communal "
        "department, office, agency, court, or regulatory/oversight body -- OR a named "
        "individual whose statement the article explicitly anchors to that body: the "
        "administrative unit's own name is given alongside (or instead of) the person's "
        "name as what they are speaking for -- e.g. 'the director of the cantonal "
        "building department said...', 'the federal office for X stated...'. Attaching "
        "the administrative unit's own name to the statement is what signals an "
        "official, representational capacity -- not the person's job title alone, and "
        "not simply the fact that they work for the state. If the same kind of state "
        "employee is speaking with no administrative unit named as backing their "
        "statement -- just their own personal account or opinion -- that is 'Civil "
        "Servant' instead, not this category."
    ),
    "Politician": (
        "The source is a Swiss political office-holder -- elected or appointed at the "
        "federal, cantonal, or communal level (a councillor, a member of parliament, a "
        "party leader, a cantonal or communal executive member) -- or a political party "
        "itself, speaking in a political capacity. A personal political opinion and an "
        "official party statement both count equally here -- there is no need to "
        "determine whether the politician is speaking personally or on behalf of their "
        "party; either way, this is Politician. Often signalled by a party name or "
        "abbreviation given in parentheses right after the person's name. A "
        "parliamentary group or faction (the party's own elected members sitting "
        "together in parliament) IS the party itself here, not a separate "
        "organization -- someone named by a role within it (e.g. 'party leader' or "
        "'faction president') is still Politician, even though a political party is, "
        "in the everyday sense, itself a group representing a particular interest: in "
        "THIS taxonomy a party is never 'Interest Group', which is reserved for "
        "non-political organizations instead. This also applies when the party is "
        "named by a short, topic-sounding nickname rather than its full name -- e.g. "
        "'the Greens'/'les Verts' (the Green party) still means the party itself, "
        "still Politician, not an ecological Interest Group (see that category's own "
        "definition for the full list of common Swiss party nicknames this covers). A "
        "FORMER politician commenting on "
        "public affairs still qualifies -- their political identity does not disappear "
        "on retirement. Restricted to SWISS political office-holders and parties: a "
        "foreign politician or party does not qualify here (see 'Other'). Excludes "
        "business executives or company representatives, even when commenting on "
        "government policy (see 'Interest Group')."
    ),
    "Interest Group": (
        "The source is an organized, non-political entity representing a particular, "
        "non-state interest -- a private company, a business or professional "
        "association, a union, an NGO, a lobby group, a think tank, a media outlet, a "
        "foundation, or a civic/residents' association (e.g. a neighbourhood "
        "association), or an organized advocacy/protest group, even an informal one, "
        "as long as it acts as a collective. IMPORTANT: a political party is, in the "
        "everyday sense of the term, also a group representing a particular interest "
        "-- but in this taxonomy it is NEVER Interest Group. Any Swiss political "
        "party, and anyone speaking as part of one (including a parliamentary group/"
        "faction, which is simply that party's own elected members, and anyone named "
        "by a role within it, e.g. 'party leader' or 'faction president'), is "
        "'Politician' instead, however partisan or interest-driven the statement is "
        "-- Interest Group is reserved for NON-political organizations: companies, "
        "business/trade bodies, unions, NGOs, associations, foundations, and the "
        "like. This includes a party commonly referred to by a short, topic-sounding "
        "nickname rather than its full name -- e.g. 'the Greens'/'les Verts' (the "
        "Green party, Switzerland's 'Parti ecologiste suisse'/'Gruene Partei der "
        "Schweiz'), 'the Socialists'/'les Socialistes' (the Social Democratic Party), "
        "or similarly for the UDC/SVP, the PLR/FDP, Le Centre, or the Vert'liberaux/"
        "pvl -- these nicknames still name the political party itself, not a loose "
        "topic-based interest group, so they are 'Politician' here, never Interest "
        "Group, even though a name like 'the Greens' sounds like it could describe an "
        "ecological advocacy group in the abstract. This category also makes NO "
        "distinction between the entity itself "
        "making a statement and an individual explicitly speaking for it: a company's "
        "owner or CEO personally criticizing a regulation that affects his business is "
        "still Interest Group, exactly as if the company itself had issued the "
        "statement, because he is speaking as the person in charge of that entity. "
        "There is no need to determine whether the entity itself or a specific "
        "individual representing it is speaking -- both count equally as Interest "
        "Group."
    ),
    "Civil Servant": (
        "The source is an individual who is, or was, employed by the state -- an "
        "official, auditor, diplomat, police officer, postal worker, etc. -- giving a "
        "personal, first-hand account specifically ABOUT their own institution, "
        "employer, working conditions, or internal practices they experienced "
        "directly -- not a general administrative/representational statement (see "
        "'Administrative Unit of the State') and not commentary on a topic "
        "unconnected to their own employment (see 'General Public'). The test "
        "against 'Administrative Unit of the State' stays the same: when the "
        "statement is backed by the name of the office, department, or agency the "
        "person belongs to as its authority, it is Administrative Unit of the State "
        "instead; when they are speaking just for themselves about what they "
        "themselves experienced inside that institution, it is Civil Servant. What "
        "makes this category distinct from 'General Public' is NOT current vs. "
        "former employment -- a FORMER employee reflecting on their own former "
        "institution from first-hand, insider knowledge still qualifies here, "
        "exactly as a currently serving employee would -- but whether the criticism "
        "is actually ABOUT that institution or employment itself (their own working "
        "conditions, internal practices, how the place they worked or work is run). "
        "A state employee -- current or former -- commenting on a topic that has "
        "nothing to do with their own job or institution is NOT Civil Servant on "
        "account of being a state employee; see 'General Public' for that case "
        "instead. This also covers an unnamed or anonymous individual identified "
        "only by where they currently or formerly work (e.g. 'sources inside Fedpol "
        "say...', 'an employee who asked not to be named...'), as long as the "
        "criticism concerns that same institution or employment, experienced "
        "first-hand -- not being personally named does not change this."
    ),
    "General Public": (
        "The source is an ordinary individual speaking only for themselves -- "
        "regardless of their profession, job title, or employment by the state -- on "
        "a matter with no institution, administration, party, or organized interest "
        "behind their statement: a resident, a survey respondent, or an independent "
        "expert, researcher, or commentator giving their own professional judgment "
        "on a topic UNCONNECTED to their own employer or institution -- e.g. a "
        "university professor, himself a state employee, giving his own outside "
        "expert opinion on a government minister's unrelated policy performance. "
        "This also covers a current or formerly state-employed person (other than a "
        "former politician, see 'Politician') when the criticism concerns a topic "
        "other than their own institution or employment -- see 'Civil Servant' for "
        "that SAME person criticizing their OWN institution or working conditions "
        "instead, which turns on what the criticism is actually about, not on "
        "employment status alone. Also covers an abstract or aggregate reference to "
        "ordinary people -- 'public opinion', 'many citizens', a group of residents "
        "-- with no named organization behind it."
    ),
    "Other": (
        "A prior analysis step already established that this criticism comes from "
        "someone other than the journalist -- so this category is never used just "
        "because the source seems hard to pin down. Use it ONLY when (a) the article "
        "genuinely does not name or identify who is voicing the criticism (e.g. 'X has "
        "faced mounting criticism in recent weeks' with nobody named), or (b) the "
        "source IS clearly named but is a foreign government or political actor "
        "outside Switzerland's own public institutions (a foreign head of state or "
        "minister) -- a case the other five categories, being Swiss-specific, cannot "
        "otherwise capture. If the article names ANY specific Swiss person, group, or "
        "outlet, one of the other five categories applies -- pick whichever fits best "
        "instead of defaulting here."
    ),
}

# Two short, self-contained illustrative scenarios per category -- these
# serve as this category's own "Yes" examples, and as every OTHER
# category's "No" example (reused verbatim: "here is a case that is
# clearly NOT this category, it's actually {other_category}"). Kept short
# on purpose (a sentence or two, not a full fake article) since they are
# few-shot illustrations of the underlying test, not training data.
CANONICAL_EXAMPLES = {
    "Administrative Unit of the State": [
        "A federal audit office publishes a report concluding that a government agency "
        "mismanaged public funds.",
        "A cantonal office is quoted together with its director's name -- e.g. 'the "
        "director of the cantonal building department said...' -- the office's own name "
        "being attached to the statement is what signals an official, representational "
        "capacity, not a personal one.",
    ],
    "Politician": [
        "A member of the national parliament says in a TV interview that, in her own "
        "opinion, the government's new policy is a mistake.",
        "A politician's name is followed by a party abbreviation in parentheses, or a "
        "political party issues its own statement criticizing a decision.",
    ],
    "Interest Group": [
        "A spokesperson for a national business association criticizes a proposed "
        "regulation on behalf of its member companies.",
        "A company's owner or CEO personally criticizes a regulation that affects his "
        "own business -- he is speaking in his own words, but because he is speaking as "
        "the person in charge of that company, this still counts as Interest Group, "
        "exactly as if the company itself had issued the statement.",
    ],
    "Civil Servant": [
        "A currently serving police officer, in a personal interview, says she is "
        "frustrated with outdated equipment -- speaking only for herself, with no job "
        "title or administrative unit attached to lend her statement any official "
        "weight.",
        "A former senior official of a federal audit or oversight body, now retired, "
        "criticizes -- based on his own first-hand insider knowledge of how it was "
        "run -- an agency he used to head; the institution's name appears only to "
        "identify where he used to work, not as the authority behind his statement, "
        "so this is still Civil Servant, not Administrative Unit of the State.",
    ],
    "General Public": [
        "A local resident tells a journalist that construction noise near her home has "
        "made daily life unbearable.",
        "A university professor, himself employed by a public university, gives his "
        "own independent expert opinion that a government minister has been "
        "insufficiently engaged on an unrelated foreign-policy file -- his "
        "employment by a state institution has nothing to do with the subject of "
        "his criticism, so this is General Public, not Civil Servant.",
    ],
    "Other": [
        "The article states that a company 'has faced mounting criticism in recent weeks' "
        "without naming who is criticizing it.",
        "A foreign head of state or minister is named as the one voicing the criticism -- "
        "a real, identified source, but outside the Swiss public-institution framework "
        "these categories are built for.",
    ],
}

# The two candidate letters read off the model's next-token logits. Must
# each be a SINGLE token for the target tokenizer in context -- verified
# at runtime by src/client.py's TransformersClient.logprob_many (and can
# be checked standalone with scripts/check_step4b_logit_tokens.py before
# committing any GPU time).
LETTERS = ("A", "B")

QUESTION_TEMPLATE = """\
You are a media analysis assistant specialised in Swiss public affairs. You are given \
information about a newspaper article in which "{keyword}" is criticized, and asked \
whether the criticism comes from a specific type of source.

{context_label}:
{article_text}

CATEGORY TO EVALUATE: {category_phrase}
Definition: {category_definition}

Example (answer: Yes): {yes_example_1}
Example (answer: Yes): {yes_example_2}
Example (answer: No, this is {no_cat_1} instead): {no_example_1}
Example (answer: No, this is {no_cat_2} instead): {no_example_2}
Example (answer: No, this is {no_cat_3} instead): {no_example_3}
Example (answer: No, this is {no_cat_4} instead): {no_example_4}
Example (answer: No, this is {no_cat_5} instead): {no_example_5}

Question: based on the {context_label} above, is the criticism of "{keyword}" genuinely \
coming from {category_phrase}?
Answer with exactly one letter and nothing else:
{letter_yes} = Yes
{letter_no} = No\
"""

CALIBRATION_KEYWORD = "the subject"
CALIBRATION_ARTICLE = "N/A"
DEFAULT_CONTEXT_LABEL = "ARTICLE"


def _build_prompt(
    category: str, keyword: str, article_text: str, order: int,
    context_label: str = DEFAULT_CONTEXT_LABEL,
) -> str:
    """order=1 -> A=Yes/B=No ; order=2 -> A=No/B=Yes (see LETTERS).
    context_label names whatever `article_text` actually is -- "ARTICLE"
    for the original direct-article flow, "SUMMARY OF THE CRITICISM" for
    the 2026-10-26 summarize-then-probe flow (see build_summary_prompt)."""
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order!r}")
    letter_yes, letter_no = LETTERS if order == 1 else (LETTERS[1], LETTERS[0])

    other_cats = [c for c in CATEGORIES if c != category]
    no_examples = [CANONICAL_EXAMPLES[c][0] for c in other_cats]

    return QUESTION_TEMPLATE.format(
        keyword=keyword,
        article_text=article_text,
        context_label=context_label,
        category_phrase=CATEGORY_PHRASE[category],
        category_definition=CATEGORY_DEFINITION[category],
        yes_example_1=CANONICAL_EXAMPLES[category][0],
        yes_example_2=CANONICAL_EXAMPLES[category][1],
        no_cat_1=other_cats[0], no_example_1=no_examples[0],
        no_cat_2=other_cats[1], no_example_2=no_examples[1],
        no_cat_3=other_cats[2], no_example_3=no_examples[2],
        no_cat_4=other_cats[3], no_example_4=no_examples[3],
        no_cat_5=other_cats[4], no_example_5=no_examples[4],
        letter_yes=letter_yes, letter_no=letter_no,
    )


def build_question_prompt(
    row: pd.Series, text_col: str, category: str, order: int,
    context_label: str = DEFAULT_CONTEXT_LABEL,
) -> str:
    """The real, article- (or summary-) grounded question for one row and
    one category, in one of the two letter orderings. `text_col` is
    whatever column holds the text to reason from -- the raw article for
    the original flow, or `source_summary` for the summarize-then-probe
    flow; pass the matching `context_label` so the prompt's own wording
    doesn't call a summary an "ARTICLE"."""
    alias = row.get("matched_alias", None)
    keyword = str(alias if pd.notna(alias) and str(alias).strip() else row.get("keyword", "")).strip()
    article_text = "" if pd.isna(row[text_col]) else str(row[text_col]).strip()
    return _build_prompt(category, keyword, article_text, order, context_label=context_label)


def build_calibration_prompt(
    category: str, order: int, context_label: str = DEFAULT_CONTEXT_LABEL,
) -> str:
    """The SAME question with the article/summary and target neutralised
    -- used ONCE per category (not per row) to measure that category's
    own intrinsic yes-bias, independent of any article content. See
    src/step4b_logit_utils.calibrate. Pass the same `context_label` the
    real questions use, so the calibration prompt matches them exactly
    except for the row-specific content."""
    return _build_prompt(category, CALIBRATION_KEYWORD, CALIBRATION_ARTICLE, order, context_label=context_label)


def letters_for_order(order: int) -> "tuple[str, str]":
    """Returns (letter_yes, letter_no) for the given order, mirroring
    _build_prompt's own logic -- used by the pipeline script to know
    which letter's probability is P(yes) for a given order."""
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order!r}")
    return LETTERS if order == 1 else (LETTERS[1], LETTERS[0])


# ---------------------------------------------------------------------------
# Pre-pass (2026-10-26 "summarize-then-probe" addition): a plain GENERATION
# step, unlike everything above. Reads the full article once and produces a
# short, factual summary of the criticism and its source for pass 2's 6
# binary probes to read instead of the raw article -- see the module
# docstring for why. Explicitly told NOT to classify the source itself, so
# it doesn't anchor pass 2 on a premature label the way the old pass 1's
# draft category did.
# ---------------------------------------------------------------------------

SUMMARY_TEMPLATE = """\
You are a media analysis assistant specialised in Swiss public affairs. In the article \
below, "{keyword}" is criticized.

ARTICLE:
{article_text}

A prior analysis step already established that this criticism is attributed, in the \
article, to some other voice the article is reporting on -- not the newspaper's own \
reporting or commentary.

In one short, self-contained paragraph, explain in your own words what exactly \
"{keyword}" is being criticized for, and who is voicing that criticism and on what \
statement, quote, or source in the article this relies. Describe this as factually and \
specifically as you can, keeping names, titles, and organizations exactly as the article \
gives them.

Do not classify the source into any category yourself -- that is a separate step. If the \
article does not make clear who is speaking, say so rather than guessing. Keep the answer \
tight and self-contained, so it does not risk being cut off before it is finished.\
"""


def build_summary_prompt(row: pd.Series, text_col: str) -> str:
    """The pre-pass prompt: reads the FULL ARTICLE (text_col should be the
    raw article column here, never source_summary itself) and asks for a
    short factual summary -- see SUMMARY_TEMPLATE. The caller runs this
    through plain generation (src/client.py's chat_many, e.g. via
    src/runner.py's run_llm_dataframe), not logprob_many -- there is no
    fixed answer set to read logits for here."""
    alias = row.get("matched_alias", None)
    keyword = str(alias if pd.notna(alias) and str(alias).strip() else row.get("keyword", "")).strip()
    article_text = "" if pd.isna(row[text_col]) else str(row[text_col]).strip()
    return SUMMARY_TEMPLATE.format(keyword=keyword, article_text=article_text)


# ---------------------------------------------------------------------------
# Pass 3 (2026-10-27 "validate-and-correct" addition): a second
# LOGIT-PROBING step -- same machinery as pass 2 (one forward pass,
# order-swap averaging, context-free calibration), reading the SAME
# summary, but asking ONE holistic question instead of 6 independent
# ones: "pass 2 concluded the source is category Y -- true or false?".
# See the module docstring's 2026-10-27 paragraph for why this is not
# just pass 2 repeated, and src/step4b_source_category_logit.py's
# compute_validation_calibration / pass-3 loop for how it's used.
# ---------------------------------------------------------------------------

# Pass-3-ONLY reminder, keyed by claimed_category, empty ("") for any
# category not listed. Historically (see the module docstring's 2026-10-28b
# entry) this restated clauses pass 3 was shown to under-apply even though
# pass 2 read the identical CATEGORY_DEFINITION text. The 2026-11-26 rewrite
# folded all of those clauses (business executive speaking personally,
# informal collectives, media outlets) directly into CATEGORY_DEFINITION's
# "Interest Group" entry above, so there is nothing left to restate here --
# left empty on purpose rather than removed, so a future pass-3-only
# reminder has an obvious place to go.
VALIDATION_REMINDER = {}

VALIDATION_QUESTION_TEMPLATE = """\
You are a media analysis assistant specialised in Swiss public affairs. In the {context_label} \
below, "{keyword}" is criticized.

{context_label}:
{article_text}

A prior automated analysis concluded that the source of this criticism belongs to the \
following category:

CLAIMED CATEGORY: {category_phrase}
Definition: {category_definition}{validation_reminder}

Example (answer: True): {yes_example_1}
Example (answer: True): {yes_example_2}
Example (answer: False -- the source is actually {no_cat_1} instead): {no_example_1}
Example (answer: False -- the source is actually {no_cat_2} instead): {no_example_2}
Example (answer: False -- the source is actually {no_cat_3} instead): {no_example_3}
Example (answer: False -- the source is actually {no_cat_4} instead): {no_example_4}
Example (answer: False -- the source is actually {no_cat_5} instead): {no_example_5}

Question: based ONLY on the {context_label} above, is this conclusion correct -- does the \
criticism of "{keyword}" genuinely come from {category_phrase}?
Answer with exactly one letter and nothing else:
{letter_true} = True
{letter_false} = False\
"""


def _build_validation_prompt(
    claimed_category: str, keyword: str, article_text: str, order: int,
    context_label: str = DEFAULT_CONTEXT_LABEL,
) -> str:
    """order=1 -> A=True/B=False ; order=2 -> A=False/B=True. Reuses
    LETTERS/letters_for_order verbatim -- same letter-bias cancellation
    as pass 2, just relabelled True/False instead of Yes/No.

    2026-10-28: now also includes the SAME CANONICAL_EXAMPLES (2 "yes"
    illustrations of claimed_category + 5 contrastive "no, this is
    actually {other category}" illustrations) that pass 2's own
    _build_prompt has always used -- see the module docstring's
    2026-10-28 changelog entry for why: a row-by-row read of job66621913's
    pass-3 errors found that in most cases the summary text ALREADY
    contained everything needed to apply a boundary rule we'd already
    written (e.g. "Trump is a foreign head of state" -> Other; a named
    CEO speaking personally -> Interest Group per its business-executive
    clause), yet pass 3 -- asking the SAME information a second time,
    holistically -- applied these rules less reliably than pass 2 did on
    the very first read. The one structural difference between the two
    prompts was these examples: pass 2 had them, pass 3 didn't, despite
    both reading identical CATEGORY_DEFINITION text. This is a prompt
    fix, not an information-source fix -- still reads source_summary,
    not the raw article.

    2026-10-28b: also inserts VALIDATION_REMINDER[claimed_category] (empty
    string for any category not in that dict) right after the definition
    -- see the module docstring's 2026-10-28b entry for the specific,
    evidence-driven clauses this reinforces for 'Interest Group'."""
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order!r}")
    letter_true, letter_false = letters_for_order(order)

    other_cats = [c for c in CATEGORIES if c != claimed_category]
    no_examples = [CANONICAL_EXAMPLES[c][0] for c in other_cats]

    return VALIDATION_QUESTION_TEMPLATE.format(
        keyword=keyword,
        article_text=article_text,
        context_label=context_label,
        category_phrase=CATEGORY_PHRASE[claimed_category],
        category_definition=CATEGORY_DEFINITION[claimed_category],
        validation_reminder=VALIDATION_REMINDER.get(claimed_category, ""),
        yes_example_1=CANONICAL_EXAMPLES[claimed_category][0],
        yes_example_2=CANONICAL_EXAMPLES[claimed_category][1],
        no_cat_1=other_cats[0], no_example_1=no_examples[0],
        no_cat_2=other_cats[1], no_example_2=no_examples[1],
        no_cat_3=other_cats[2], no_example_3=no_examples[2],
        no_cat_4=other_cats[3], no_example_4=no_examples[3],
        no_cat_5=other_cats[4], no_example_5=no_examples[4],
        letter_true=letter_true, letter_false=letter_false,
    )


def build_validation_prompt(
    row: pd.Series, text_col: str, claimed_category: str, order: int,
    context_label: str = DEFAULT_CONTEXT_LABEL,
) -> str:
    """The real, row-grounded validation question: does pass 2's own
    chosen category for this row hold up under one holistic re-read of
    the same summary? `claimed_category` is whatever pass 2 wrote to
    `source_category` for this row -- the caller reads it off the row
    and passes it in, this function doesn't look it up itself."""
    alias = row.get("matched_alias", None)
    keyword = str(alias if pd.notna(alias) and str(alias).strip() else row.get("keyword", "")).strip()
    article_text = "" if pd.isna(row[text_col]) else str(row[text_col]).strip()
    return _build_validation_prompt(claimed_category, keyword, article_text, order, context_label=context_label)


def build_validation_calibration_prompt(
    claimed_category: str, order: int, context_label: str = DEFAULT_CONTEXT_LABEL,
) -> str:
    """Same empty-summary neutralisation as build_calibration_prompt, for
    pass 3's own question shape -- measures, once per claimed category
    (not per row), how often THIS validation question's wording defaults
    to True independent of any real content."""
    return _build_validation_prompt(claimed_category, CALIBRATION_KEYWORD, CALIBRATION_ARTICLE, order, context_label=context_label)
