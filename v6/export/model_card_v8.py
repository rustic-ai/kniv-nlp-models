"""Write a kniv v8 release's model card (``README.md``).

    uv run python -m v6.export.model_card_v8 --model ettin-17m --out release-v8/ettin-17m

The linguistic layer (tagging, parsing, NER, roles, dialogue acts,
coreference) is v7.1's, unchanged; its rows repeat v7.1's scores. Knowledge
rows are v8 readings at the shipped settings, beside v7.1 of the same size.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .model_card import GITHUB, MODELS as V7, ORG
from .runtime_package import SOURCE as V7_PACKAGE

V8_DATE = "2026-11-28"
PACKAGE = "kniv_v8"      # the runtime package's name in a v8 release folder
ORDER = ("tiny", "small", "medium", "large", "xlarge-d", "xlarge-u")
ROLE = {"xlarge-d": "teacher", "xlarge-u": "teacher"}

# Per release folder: the v8 readings ("v8") and v7.1's in the same protocol
# ("v71"), each a string as printed. Fact precision on held-out short texts
# (M1) is points of precision at v7.1's recall, two LLM judges agreeing, with
# a 95% paired bootstrap interval; false facts are per 100 texts at that recall.
def _v7(model: str) -> dict:
    return V7[model]


def ling(model: str) -> list[tuple[str, str, str]]:
    """The linguistic layer's rows: v7.1.2's heads, unchanged, so one value in both columns."""
    s = V7[model]["scores"]
    rows = [("part of speech (UD English EWT, UPOS accuracy)", s["pos"]),
            ("lemma / morphology (exact match)", s["lemma_morph"]),
            ("dependencies (UAS / LAS)", s["uas_las"]),
            ("named entities (OntoNotes 5, F1)", s["ner"]),
            ("semantic roles (end to end, F1)", s["srl_e2e"]),
            ("dialogue acts (F1)", s["cls"]),
            ("coreference (LitBank, CoNLL F1)", s["coref"])]
    return [(b, v, v) for b, v in rows]


def facts_rows(p8: str, d: str, p71: str, ff8: str, dff: str, ff71: str) -> list[tuple[str, str, str]]:
    return [("Facts in short texts: precision at v7.1's recall", f"**{p8}** ({d} points)", p71),
            ("Facts in short texts: false facts per 100 texts at that recall", f"**{ff8}** ({dff})", ff71)]


SPEAK_MARGIN = ("the relation margin alone decides facts with a speaker as an argument (\"I live in ...\"); "
                "the verifier reads every other fact")
SPEAK_VER = "the verifier reads facts with a speaker as an argument like any other fact"
VETO_OFF = ("for the 96 common relations the model was trained on (place of birth, employer, ...), the "
            "relation margin decides; at 0 the verifier never vetoes them")
VETO_ON = ("for the 96 common relations the model was trained on (place of birth, employer, ...), the "
           "relation margin decides and the verifier vetoes only a fact below this probability")


SCOPE_ALL = ("the verifier decides every relation you name, reading your description for the ones it was not "
             "trained on. `trained`: it decides only the relations it was trained on and {rest} decides the "
             "others; `conversation`: every relation in a conversation, the trained ones elsewhere")


def int8_text(shared: str, flips: str, gold: str) -> str:
    return (f"`int8=True` loads block-wise 8-bit encoder passes and verifier, and tracks fp32 closely. "
            f"On held-out texts {shared} of facts are the same as fp32, the verifier's keep-or-drop "
            f"decision changes on {flips} of the facts it reads, and every linguistic and benchmark "
            f"score is within {gold} points.")


QS_CONV = ["user lives in Berlin positive asserted", "user employer Siemens positive asserted"]
QS_HALLECK = ["Henry Wager Halleck date of birth January 16 , 1815 positive asserted",
              "Henry Wager Halleck date of death January 9 , 1872 positive asserted",
              "Henry Wager Halleck military branch United States Army positive asserted",
              "Henry Wager Halleck military branch Confederate army negative asserted"]
OPEN_JOIN = "Henry Wager Halleck | join | the Confederate army negative -> military branch"
OPEN_WAS = "Henry Wager Halleck | was | a United States Army officer positive -> military branch"

STUDENT_ABOUT = ("The {size} model is a distilled student. Its knowledge layer and verifier learned "
                 "from the two v8 teachers ([kniv-v8-xlarge-u-en](https://huggingface.co/{org}/kniv-v8-xlarge-u-en) "
                 "and [kniv-v8-xlarge-d-en](https://huggingface.co/{org}/kniv-v8-xlarge-d-en)).")

MODELS: dict[str, dict] = {
    "ettin-17m": {
        "size": "tiny", "repo": "kniv-v8-tiny-en", "run": "ettin-17m-s-v8f3t", "verifier": "ettin-17m-s-v8f3t-ver3own",
        "about": STUDENT_ABOUT.replace("{size}", "tiny") + " It is the smallest and fastest v8 model, built "
                 "for CPUs and browsers.",
        "changes": "- 18 points more precise on held-out short texts at v7.1 tiny's recall, with 308 fewer "
                   "false facts per 100 texts.\n"
                   "- Stronger on new relations: CoNLL04 (mostly relations it never trained on) 0.203 -> 0.456 "
                   "with gold entities; FewRel zero-shot 0.773 -> 0.849 (5-way).\n"
                   "- Exact on 147 of 400 templated business conversations (v7.1: 22).\n"
                   "- New outputs: schema-free facts and the fact verifier (above).",
        "qs_conv": QS_CONV, "qs_halleck": QS_HALLECK,
        "qs_open": [OPEN_JOIN + "    (INT8 only, verifier 0.20 at the threshold; fp32 drops it)", OPEN_WAS],
        "threshold": "0.6", "veto": "0.0", "veto_text": VETO_OFF, "speakers": "margin", "speakers_text": SPEAK_MARGIN,
        "int8_text": int8_text("96.3%", "0.45%", "0.2"),
        "rows": ling("ettin-17m") + facts_rows("0.403", "+18.2 [+14.8, +21.4]", "0.221",
                                               "220", "-308 [-378, -243]", "528") + [
            ("Business conversations, templated: exact / precision / recall", "**147** / 400, 0.723 / 0.496",
             "22 / 400, 0.862 / 0.096"),
            ("Business conversations, natural: exact / precision / recall", "3 / 212, 0.151 / 0.468",
             "4 / 212, 0.303 / 0.173"),
            ("CoNLL04 relations, gold / predicted entities (F1)", "**0.456 / 0.316**", "0.203 / 0.157"),
            ("Re-DocRED, gold / predicted entities (F1)", "0.644 / 0.546", "0.644 / 0.543"),
            ("FewRel zero-shot, 5 / 10 / 15-way (macro F1)", "**0.849 / 0.699 / 0.627**", "0.773 / 0.609 / 0.487"),
            ("CrossNER, entity types (mean F1 of 4 domains)", "0.434", "0.434"),
            ("Few-NERD, entity types (F1)", "0.429", "0.429"),
            ("Schema-free facts: precision / true facts per text", "0.808 / 0.88", "-")],
        "extra_notes": "",
        "cpu": ("2.33", "3.07"),
        "limits": "- **Natural conversations.** The tiny is exact on 3 of 212 natural business "
                  "conversations; it finds about half their facts, and many of the facts it returns there "
                  "are wrong. For conversational memory, use a larger v8 model.\n"
                  "- **Speaker facts** skip the verifier (`ver_speakers`), so they have v7.1-style "
                  "precision.\n",
    },
    "ettin-32m": {
        "size": "small", "repo": "kniv-v8-small-en", "run": "ettin-32m-v8f2t", "verifier": "ettin-32m-v8f2t-ver3biz",
        "about": STUDENT_ABOUT.replace("{size}", "small"),
        "changes": "- 14 points more precise on held-out short texts at v7.1 small's recall, with 244 fewer "
                   "false facts per 100 texts.\n"
                   "- Stronger on new relations: CoNLL04 0.217 -> 0.419 with gold entities.\n"
                   "- Exact on 198 of 400 templated (v7.1: 77) and 34 of 212 natural business "
                   "conversations (v7.1: 4).\n"
                   "- New outputs: schema-free facts and the fact verifier (above).",
        "qs_conv": QS_CONV, "qs_halleck": QS_HALLECK, "qs_open": [OPEN_JOIN],
        "threshold": "0.6", "veto": "0.0", "veto_text": VETO_OFF, "speakers": "verifier", "speakers_text": SPEAK_VER,
        "int8_text": int8_text("97.1%", "0.68%", "0.2"),
        "rows": ling("ettin-32m") + facts_rows("0.394", "+14.4 [+10.8, +18.0]", "0.250",
                                               "256", "-244 [-318, -177]", "500") + [
            ("Business conversations, templated: exact / precision / recall", "**198** / 400, 0.902 / 0.658",
             "77 / 400, 0.854 / 0.360"),
            ("Business conversations, natural: exact / precision / recall", "**34** / 212, 0.442 / 0.699",
             "4 / 212, 0.292 / 0.171"),
            ("CoNLL04 relations, gold / predicted entities (F1)", "**0.419 / 0.289**", "0.217 / 0.182"),
            ("Re-DocRED, gold / predicted entities (F1)", "0.670 / 0.560", "0.672 / 0.567"),
            ("FewRel zero-shot, 5 / 10 / 15-way (macro F1)", "0.770 / 0.659 / 0.572", "0.787 / 0.667 / 0.577"),
            ("CrossNER, entity types (mean F1 of 4 domains)", "0.410", "0.410"),
            ("Few-NERD, entity types (F1)", "0.461", "0.461"),
            ("Schema-free facts: precision / true facts per text", "0.742 / 1.12", "-")],
        "extra_notes": "",
        "cpu": ("3.53", "3.50"),
        "limits": "- **Document relations.** On Re-DocRED it is level with v7.1 small with gold entities "
                  "and 0.7 [0.1, 1.4] points under end to end (95% paired interval).\n"
                  "- **FewRel zero-shot** is 0.5 to 1.7 points under v7.1 small.\n",
    },
    "ettin-68m": {
        "size": "medium", "repo": "kniv-v8-medium-en", "run": "ettin-68m-v8f3t", "verifier": "ettin-68m-v8f3t-ver3biz",
        "about": STUDENT_ABOUT.replace("{size}", "medium"),
        "changes": "- 16 points more precise on held-out short texts at v7.1 medium's recall, with 345 fewer "
                   "false facts per 100 texts.\n"
                   "- Stronger on new relations: CoNLL04 0.136 -> 0.389 with gold entities; FewRel zero-shot "
                   "0.749 -> 0.785 (5-way).\n"
                   "- Exact on 162 of 400 templated (v7.1: 65) and 47 of 212 natural business "
                   "conversations (v7.1: 8).\n"
                   "- New outputs: schema-free facts and the fact verifier (above).",
        "qs_conv": QS_CONV, "qs_halleck": QS_HALLECK, "qs_open": [OPEN_JOIN],
        "threshold": "0.6", "veto": "0.0", "veto_text": VETO_OFF, "speakers": "verifier", "speakers_text": SPEAK_VER,
        "int8_text": int8_text("97.2%", "0.11%", "0.2"),
        "rows": ling("ettin-68m") + facts_rows("0.401", "+16.3 [+13.3, +19.0]", "0.238",
                                               "304", "-345 [-429, -268]", "649") + [
            ("Business conversations, templated: exact / precision / recall", "**162** / 400, 0.874 / 0.548",
             "65 / 400, 0.876 / 0.313"),
            ("Business conversations, natural: exact / precision / recall", "**47** / 212, 0.519 / 0.784",
             "8 / 212, 0.412 / 0.208"),
            ("CoNLL04 relations, gold / predicted entities (F1)", "**0.389 / 0.291**", "0.136 / 0.130"),
            ("Re-DocRED, gold / predicted entities (F1)", "0.697 / 0.595", "0.703 / 0.605"),
            ("FewRel zero-shot, 5 / 10 / 15-way (macro F1)", "**0.785 / 0.679 / 0.587**", "0.749 / 0.636 / 0.571"),
            ("CrossNER, entity types (mean F1 of 4 domains)", "0.453", "0.452"),
            ("Few-NERD, entity types (F1)", "0.462", "0.478"),
            ("Schema-free facts: precision / true facts per text", "0.767 / 1.13", "-")],
        "extra_notes": "",
        "cpu": ("4.89", "4.39"),
        "limits": "- **Document relations.** On Re-DocRED it is 0.6 [0.2, 1.0] / 1.0 [0.5, 1.5] points under v7.1 medium "
                  "(gold / predicted entities, 95% paired intervals). Where long-document relations "
                  "matter most, use v7.1.\n"
                  "- **Entity types you name.** v8 learns a prior over entity types where v7.1 used a flat "
                  "one, so typing against your own entity types is 1.6 points under v7.1 on Few-NERD and "
                  "level on CrossNER.\n",
    },
    "modernbert-base": {
        "size": "large", "repo": "kniv-v8-large-en", "run": "modernbert-base-v8f3t", "verifier": "modernbert-base-v8f3t-ver3biz",
        "about": STUDENT_ABOUT.replace("{size}", "large"),
        "changes": "- 17 points more precise on held-out short texts at v7.1 large's recall, with 204 fewer "
                   "false facts per 100 texts.\n"
                   "- Stronger on new relations: CoNLL04 0.265 -> 0.429 with gold entities; FewRel zero-shot "
                   "0.798 -> 0.852 (5-way).\n"
                   "- Exact on 231 of 400 templated (v7.1: 48) and 96 of 212 natural business "
                   "conversations (v7.1: 5).\n"
                   "- New outputs: schema-free facts and the fact verifier (above).",
        "qs_conv": QS_CONV, "qs_halleck": QS_HALLECK, "qs_open": [OPEN_JOIN, OPEN_WAS + "    (verifier 0.22, just above the 0.2 threshold)"],
        "threshold": "0.6", "veto": "0.0", "veto_text": VETO_OFF, "speakers": "verifier", "speakers_text": SPEAK_VER,
        "int8_text": int8_text("97.6%", "0.11%", "0.2"),
        "rows": ling("modernbert-base") + facts_rows("0.467", "+17.3 [+13.1, +21.1]", "0.293",
                                               "185", "-204 [-262, -154]", "389") + [
            ("Business conversations, templated: exact / precision / recall", "**231** / 400, 0.912 / 0.719",
             "48 / 400, 1.000 / 0.281"),
            ("Business conversations, natural: exact / precision / recall", "**96** / 212, 0.729 / 0.874",
             "5 / 212, 0.444 / 0.165"),
            ("CoNLL04 relations, gold / predicted entities (F1)", "**0.429 / 0.367**", "0.265 / 0.236"),
            ("Re-DocRED, gold / predicted entities (F1)", "0.713 / 0.603", "0.725 / 0.608"),
            ("FewRel zero-shot, 5 / 10 / 15-way (macro F1)", "**0.852 / 0.756 / 0.723**", "0.798 / 0.666 / 0.622"),
            ("CrossNER, entity types (mean F1 of 4 domains)", "0.496", "0.503"),
            ("Few-NERD, entity types (F1)", "0.467", "0.489"),
            ("Schema-free facts: precision / true facts per text", "0.770 / 1.68", "-")],
        "extra_notes": "",
        "cpu": ("4.84", "4.02"),
        "limits": "- **Document relations.** On Re-DocRED it is 1.2 [0.7, 1.6] points under v7.1 large with gold "
                  "entities (95% paired interval) and level end to end. Where long-document relations "
                  "matter most, use v7.1.\n"
                  "- **Entity types you name.** v8 learns a prior over entity types where v7.1 used a flat "
                  "one, so typing against your own entity types is 2.2 points under v7.1 on Few-NERD and "
                  "level on CrossNER.\n",
    },
    "ultrabert-380m": {
        "size": "xlarge-u", "repo": "kniv-v8-xlarge-u-en", "run": "ultrabert-380m-v8p3-d123",
        "verifier": "ultrabert-380m-v8p3-d123-ver3g",
        "about": "The xlarge-u model is one of the two v8 teachers. Of the two it is the stronger on new "
                 "entity types and on FewRel, and it reads longer windows than xlarge-d (1,024 subwords).",
        "changes": "- 17 points more precise on held-out short texts at v7.1 xlarge-u's recall, with 89 "
                   "fewer false facts per 100 texts.\n"
                   "- Stronger on new relations: CoNLL04 0.456 -> 0.519 with gold entities; FewRel zero-shot "
                   "0.729 / 0.675 / 0.550 -> 0.747 / 0.772 / 0.645 (5 / 10 / 15-way).\n"
                   "- Better entity typing: CrossNER 0.574 -> 0.593 (v7.1 in the same protocol).\n"
                   "- Exact on 317 of 400 templated (v7.1: 121) and 45 of 212 natural business conversations "
                   "(v7.1: 19).\n"
                   "- New outputs: schema-free facts and the fact verifier (above).",
        "qs_conv": QS_CONV, "qs_halleck": QS_HALLECK, "qs_open": [OPEN_JOIN],
        "threshold": "0.6", "veto": "0.0001", "veto_text": VETO_ON, "speakers": "verifier", "speakers_text": SPEAK_VER,
        "scope": "all", "scope_text": SCOPE_ALL.format(rest="the relation margin"),
        "int8_text": int8_text("97.0%", "0.34%", "0.3"),
        "rows": ling("ultrabert-380m") + facts_rows("0.565", "+16.8 [+11.7, +21.9]", "0.396",
                                                    "127", "-89 [-132, -52]", "216") + [
            ("Business conversations, templated: exact / precision / recall", "**317** / 400, **0.956 / 0.879**",
             "121 / 400, 0.798 / 0.563"),
            ("Business conversations, natural: exact / precision / recall", "**45** / 212, **0.526 / 0.877**",
             "19 / 212, 0.418 / 0.400"),
            ("CoNLL04 relations, gold / predicted entities (F1)", "**0.519 / 0.351**", "0.456 / 0.283"),
            ("Re-DocRED, gold / predicted entities (F1)", "0.726 / 0.611", "0.728 / 0.616"),
            ("FewRel zero-shot, 5 / 10 / 15-way (macro F1)", "0.747 / **0.772 / 0.645**", "0.729 / 0.675 / 0.550"),
            ("CrossNER, entity types (mean F1 of 4 domains)", "**0.593**", "0.574"),
            ("Few-NERD, entity types (F1)", "0.524", "0.529"),
            ("Schema-free facts: precision / true facts per text", "0.777 / 1.36", "-")],
        "extra_notes": " The v7.1 column for CrossNER and Few-NERD is v7.1 measured again in this "
                       "protocol, so it differs slightly from v7.1's card. FewRel varies widely between "
                       "samplings of the classes (5-way: 0.747 +- 0.175 over 5 seeds); its 5- and 10-way "
                       "values are close within that spread.",
        "cpu": ("3.80", "5.66"),
        "limits": "- **Relations it never trained on.** For a relation outside its training the verifier "
                  "keeps few wrong facts and also finds few of the true ones: on 95 such relations with the "
                  "entities given, precision is 0.78 and recall 0.11. Lower `ver_threshold` for recall (at 0.5: "
                  "0.73 / 0.14), or set `ver_scope` to `trained` for the relation margin's reading there "
                  "(0.34 / 0.16).\n"
                  "- **Hedged statements about a new relation.** For a relation outside its training the "
                  "verifier's probability also depends on which other candidate facts it reads in the same "
                  "pass, and a hedged statement (\"I might move to Tallinn\") can fall just under "
                  "`ver_threshold`: of 20 such templated conversations it keeps the hypothetical fact in 7.\n",
    },
    "deberta-v3-large": {
        "size": "xlarge-d", "repo": "kniv-v8-xlarge-d-en", "run": "deberta-v3-large-v8p3-d123t-span",
        "verifier": "deberta-v3-large-v8p3-d123-ver3g",
        "about": "The xlarge-d model is one of the two v8 teachers. It is exact on more templated business "
                 "conversations than any other v8 model: 343 of 400.",
        "changes": "- 24 points more precise on held-out short texts at v7.1 xlarge-d's recall, with 154 "
                   "fewer false facts per 100 texts.\n"
                   "- Stronger on new relations: CoNLL04 0.429 -> 0.525 with gold entities, 0.330 -> 0.407 "
                   "end to end.\n"
                   "- Exact on 343 of 400 templated (v7.1: 146) and 67 of 212 natural business "
                   "conversations (v7.1: 9).\n"
                   "- New outputs: schema-free facts and the fact verifier (above).",
        "qs_conv": QS_CONV,
        "qs_halleck": QS_HALLECK[:3],
        "qs_open": ["January 16 , 1815 | – | January 9 , 1872 positive -> date of death    (a parse error: "
                    "the two dates read as a statement)", OPEN_JOIN, OPEN_WAS],
        "threshold": "0.6", "veto": "0.05", "veto_text": VETO_ON, "speakers": "verifier", "speakers_text": SPEAK_VER,
        "scope": "all", "scope_text": SCOPE_ALL.format(rest="a second relation head"),
        "int8_text": int8_text("98.5%", "0.34%", "0.1"),
        "route_text": " With `ver_scope` set to `trained`, a second relation head scores relations outside "
                      "the ones the model was trained on. A second type-label path, v7.1's, names the type "
                      "of each entity the model keeps.",
        "rows": ling("deberta-v3-large") + facts_rows("0.615", "+24.1 [+20.2, +27.9]", "0.374",
                                                      "104", "-154 [-189, -122]", "258") + [
            ("Business conversations, templated: exact / precision / recall", "**343** / 400, **0.946 / 0.912**",
             "146 / 400, 0.744 / 0.502"),
            ("Business conversations, natural: exact / precision / recall", "**67** / 212, **0.529 / 0.916**",
             "9 / 212, 0.338 / 0.327"),
            ("CoNLL04 relations, gold / predicted entities (F1)", "**0.525 / 0.407**", "0.429 / 0.330"),
            ("Re-DocRED, gold / predicted entities (F1)", "0.736 / 0.624", "0.733 / 0.627"),
            ("FewRel zero-shot, 5 / 10 / 15-way (macro F1)", "0.713 / 0.621 / 0.608", "0.731 / 0.620 / 0.602"),
            ("CrossNER, entity types (mean F1 of 4 domains)", "0.495", "**0.506**"),
            ("Few-NERD, entity types (F1)", "0.453", "**0.479**"),
            ("Schema-free facts: precision / true facts per text", "0.809 / 1.86", "-")],
        "pt_note": " So are this model's second relation head and second type-label path.",
        "extra_notes": " The v7.1 column for CrossNER and Few-NERD is v7.1 measured again in this "
                       "protocol, so it differs from v7.1's card. Re-DocRED is read from the relation margin; "
                       "with the shipped veto it is 0.741 with gold entities.",
        "cpu": ("3.55", "2.03"),
        "limits": "- **Entity types you name.** Typing against your own entity types is below v7.1: "
                  "Few-NERD -2.6 points, CrossNER -1.0 (paired, same items). Where typed entities matter "
                  "more than facts, use xlarge-u or compare with v7.1.\n"
                  "- **Relations it never trained on.** For a relation outside its training the verifier "
                  "keeps few wrong facts and also finds few of the true ones: on 95 such relations with the "
                  "entities given, precision is 0.92 and recall 0.17. Lower `ver_threshold` for recall (at 0.5: "
                  "0.90 / 0.18).\n",
    },
}


CARD = """---
license: apache-2.0
language:
- en
library_name: onnx
base_model: {base}
pipeline_tag: token-classification
metrics:
- f1
- accuracy
tags:
- multi-task
- nlp
- information-extraction
- named-entity-recognition
- ner
- entity-extraction
- relation-extraction
- open-information-extraction
- fact-verification
- zero-shot
- part-of-speech-tagging
- lemmatization
- morphology
- dependency-parsing
- semantic-role-labeling
- coreference-resolution
- sentiment-analysis
- dialogue-act-classification
- knowledge-graph
- conversational-memory
- agent-memory
- encoder
- {arch_tag}
- onnx
- fp16
- int8
- quantized
---

# kniv v8 {size} ({base_short})

One English encoder for full linguistic analysis and knowledge extraction.
Name your entity types and relations at inference time, or give none and get
schema-free facts.

- **Linguistic layer:** part of speech, morphology, lemmas, named entities,
  dependency trees, semantic roles, dialogue act and sentiment per sentence,
  coreference.
- **Knowledge layer:** entities of the types you name, facts for the
  relations you name (a name plus an optional description), and for every
  fact its polarity, modality, holder and time. In a conversation each
  speaker is an entity, so "I live in Berlin" yields `(user, lives in, Berlin)`.
- **Fact verifier (new in v8):** reads every candidate fact again in its
  context, decides whether the text states it, and sets its polarity and
  modality.
- **Schema-free facts (new in v8):** (subject, predicate, object) facts
  decoded from the linguistic layer, with no relation schema needed. The
  verifier keeps the ones the text states, and each maps to the nearest
  known relation.

{about}

{family}

## What changed from v7.1

v8 keeps v7.1's encoder and linguistic layer and retrains the knowledge
layer. Against [{v7repo}](https://huggingface.co/{org}/{v7repo}) (v7.1.2), the
model of the same size:

{changes}

The tagging, parsing, NER, semantic-role, dialogue-act and coreference
outputs are those of v7.1.2. v7 stays available at
[{v7repo}](https://huggingface.co/{org}/{v7repo}).

**Upgrading from v7.1.** Change the repository name and the import: v8's
package is `{pkg}` (v7's is `kniv_v7`). The interface is the same, with new
output fields (below). `kniv_v7` does not run v8 models: it would skip the
verifier. The two packages can be loaded in one process.

## Model details

| | |
|---|---|
| developed by | Dragonscale ([{org}](https://huggingface.co/{org})) |
| model type | multi-task transformer encoder with a fact verifier |
| version | kniv v8.0 (`{run}`, verifier `{verifier}`), {v8_date} |
| previous version | [{v7repo}](https://huggingface.co/{org}/{v7repo}) (v7.1.2) |
| base model | [{base}](https://huggingface.co/{base}) |
| input | up to {window} subwords per window |
| language | English |
| licence | Apache-2.0 |

## Uses

**Intended.** Analysing English prose and conversations; extracting entities
and facts for your own schema without fine-tuning, or schema-free facts, for
agent memory, knowledge graphs, search and document analytics.

**Out of scope.**
- Languages other than English.
- Acting on extracted facts without review where errors matter (medical,
  legal, financial or employment decisions about people).
- Profiling individuals without their consent.

## Installation

Everything needed to run the model is in this repository: the ONNX graphs,
the tokenizer, the settings, and the `{pkg}` Python package that turns text
into results. Download the repository and put it on your Python path.

```bash
pip install onnxruntime tokenizers numpy huggingface_hub
```

```python
import sys
from huggingface_hub import snapshot_download

path = snapshot_download("{org}/{repo}")    # includes {pkg}/
sys.path.insert(0, path)
from {pkg} import Kniv
```

## Quick start

```python
kniv = Kniv(path)
out = kniv.analyse(
    turns=[("user", "I live in Berlin and work for Siemens."),
           ("assistant", "Nice, how long have you been there?")],
    relations=[{{"name": "lives in", "description": "the place where the head resides"}},
               {{"name": "employer", "description": "the organization the head works for"}}],
    entity_types=[{{"name": "location"}}, {{"name": "organization"}}, {{"name": "person"}}])

w = out[0]
for f in w["facts"]:
    print(w["entities"][f["head"]]["text"], f["relation"], w["entities"][f["tail"]]["text"],
          f["polarity"], f["modality"])
{qs_conv}
```

A negated statement, and schema-free facts with `open_facts=True`:

```python
out = kniv.analyse(
    "Henry Wager Halleck (January 16, 1815 – January 9, 1872) was a United States Army "
    "officer, scholar, and lawyer. He did not join the Confederate army.",
    relations=[{{"name": "date of birth", "description": "date on which the subject was born"}},
               {{"name": "date of death", "description": "date on which the subject died"}},
               {{"name": "military branch", "description": "branch to which this person belongs"}}],
    entity_types=[{{"name": "person"}}, {{"name": "organization"}}, {{"name": "date"}}],
    open_facts=True)

w = out[0]
for f in w["facts"]:
    print(w["entities"][f["head"]]["text"], f["relation"], w["entities"][f["tail"]]["text"],
          f["polarity"], f["modality"])
{qs_halleck}
for f in w["open_facts"]:
    print(f["subject"]["text"], "|", f["predicate"]["text"], "|", f["object"]["text"],
          f["polarity"], "->", f["nearest_relation"]["name"])
{qs_open}
```

These are this model's outputs, the same in fp32 and INT8 unless a line says otherwise.
(The first sentence is from the English Wikipedia article on Henry Halleck, CC BY-SA 4.0.)
Pass text as `kniv.analyse(text, ...)` (paragraphs separated by blank lines)
or a conversation as `turns`. `analyse` returns one record per window:

| key | content |
|---|---|
| `tokens`, `sentences` | words; sentence spans (and speakers) |
| `words` | per word: `pos`, `morph`, `lemma`, `head` (0 = root, else 1-based), `deprel` |
| `ner` | `[type, start, end)` named-entity spans |
| `srl` | frames: `predicate` and `args` as `[role, start, end)` |
| `sentence_layers` | per sentence: dialogue acts (`cls`), `sentiment` |
| `coref` | clusters of `[start, end]` word spans (inclusive) |
| `entities` | type, text, mentions, spans (speakers first in a conversation) |
| `facts` | `head`, `relation`, `tail` (indices into `entities`), `margin`, `polarity`, `modality`, `holder`, `time`; v8: `verifier` (the probability that the text states the fact, where the verifier read it) and `verdict` |
| `open_facts` | with `open_facts=True`: `subject`, `predicate`, `object`, `polarity`, `modality`, `holder`, `time`, `verifier`, `nearest_relation` (`name`, `similarity`) |

`verdict` is one of `supported`, `not_supported`, `negated`, `hypothetical`,
`planned`, `desired`, `questioned`, `reported`; polarity and modality follow it.
`kniv.extract(...)` returns entities and facts only. Without `entity_types`,
entities get six coarse types (PER, ORG, LOC, TIME, NUM, MISC).

### Settings

The verifier's settings are in `calibration.json` under `"verifier"` and can
be changed on the `Kniv` object at run time. The [guide](GUIDE.md) says when to change them.

| setting | value | effect |
|---|---|---|
| `ver_threshold` | {threshold} | a fact the verifier reads is kept at probability ≥ this |
| `ver_veto` | {veto} | {veto_text} |
| `open_threshold` | 0.2 | schema-free facts are kept at verifier probability ≥ this |
| `ver_speakers` | `{speakers}` | {speakers_text} |
{scope_row}
Lower `ver_threshold` for recall, raise it for precision. `Kniv(path,
verifier=False)` turns the verifier off: decisions come from the relation
margin alone, as in v7.1, at v7.1's speed.

### Variants

| variant | load | for |
|---|---|---|
| fp32 | `Kniv(path)` | reference |
| FP16 | `Kniv(path, variant="fp16")` | half the download; GPUs (`providers=["CUDAExecutionProvider"]`) |
| INT8 | `Kniv(path, int8=True)` | CPU speed |

{int8_text}

### PyTorch

`model.pt` holds the PyTorch weights of the encoder and its heads. They are
used through the model code in [kniv-nlp-models]({github}). The fact verifier
is in the ONNX graphs only.{pt_note}

## How it works

One encoder runs up to four times per window:

1. **Plain pass.** Every linguistic head, coreference and the entity typer.
2. **Label pass.** Your type and relation names become vectors, cached per
   schema.
3. **Marker pass.** The window with every entity mention marked. Every entity
   pair is scored against every relation; the best candidates go on.
4. **Verifier pass (v8).** The marked window again, with the candidate facts
   after it. A small adapter and head read each candidate in context and give
   a verdict: supported, not supported, negated, hypothetical, planned, desired,
   questioned or reported.{route_text}

Schema-free facts are decoded by rules from the plain pass's parse, roles and
coreference, then read by the verifier like any candidate.

## Results

Scores are on held-out test data. The v7.1 column is
[{v7repo}](https://huggingface.co/{org}/{v7repo}), the model of the same size, in
the same protocol.

| benchmark | v8 | v7.1 |
|---|---|---|
{results_rows}

**Facts in short texts** is a fact-precision test on 500 held-out short
texts (prose and conversations) with each text's own relation schema: every
fact either model returns is checked by two LLM judges, and a fact counts as
correct when both judges find the text states it. It reports precision at
v7.1's recall (points, with a 95% paired bootstrap interval) and the false
facts per 100 texts at that recall. **Business conversations** are
held-out conversations with a known set of facts each, templated and
natural; a conversation counts as exact when its facts are exactly the
expected ones. **CoNLL04** relations are mostly ones the model never trained
on, read with the verifier at its default threshold. **Schema-free facts**
are judged the same way on a sample of the held-out short texts: the
precision of the facts kept at `open_threshold` and the true facts kept per
text.{extra_notes}

### Speed

CPU time against v7.1 of the same size (INT8, the same machine):

| text | v8 / v7.1 |
|---|---|
| 100 short texts | {cpu_short}x |
| one 500-word window | {cpu_long}x |

The verifier pass accounts for most of the added time. Where speed matters
more than precision, `Kniv(path, verifier=False)` runs at v7.1's speed.

## Bias, risks and limitations

The [guide](GUIDE.md) covers the verifier's settings and the known failure
modes and their workarounds.

- **Coverage.** People, places and organisations from well-covered regions
  are recognised and related more reliably than others.
- **Privacy.** The model extracts facts about people, speakers included.
  Store and use them with the consent and data-protection care that implies.
- **Facts are candidates.** Each fact carries its confidence (`verifier`,
  `margin`). Treat it as a candidate, not verified truth, and keep a human in
  the loop where facts about people drive decisions.
{limits}- **Schema-free facts** come from rules over the parse and roles, so they
  miss facts the parse gets wrong. Their predicates are the text's own
  words, and the nearest known relation they map to is not always the
  right one; check `nearest_relation` before relying on it.
- **Entity grouping** is rule-based. Partial names ("Obama" / "Barack
  Obama") are not merged.
- **Per-window facts.** Facts are not linked across windows or documents.
- **Long windows.** Text past {window} subwords in a window is not analysed.
- **English only.**

## Changelog

**v8.0 ({v8_date}).** First v8 release: the fact verifier, schema-free
facts, a retrained knowledge layer and leading articles trimmed from
reported mentions ("the relationship" -> "relationship"). The linguistic
layer is v7.1.2's.

## Licence

Apache-2.0. The base encoder ([{base}](https://huggingface.co/{base})) is {base_licence}.

## Citation

```bibtex
@misc{{kniv_v8_2026,
  title        = {{kniv v8: one encoder for linguistic analysis, schema-conditioned and schema-free knowledge extraction}},
  author       = {{{{Dragonscale}}}},
  year         = {{2026}},
  howpublished = {{\\url{{https://huggingface.co/{org}/{repo}}}}}
}}
```

## Contact

Questions and issues: [{github}/issues]({github}/issues).
"""


def family(current: str) -> str:
    rows = ["| model | base encoder | role |", "|---|---|---|"]
    for size in ORDER:
        key = next((k for k, m in MODELS.items() if m["size"] == size), None)
        if key is None:
            continue
        m = MODELS[key]
        name = f"[{m['repo']}](https://huggingface.co/{ORG}/{m['repo']})"
        if key == current:
            name = f"**{m['repo']}** (this model)"
        rows.append(f"| {name} | {_v7(key)['base'].split('/')[-1]} | {ROLE.get(size, 'distilled student')} |")
    return "**The kniv v8 models**, smallest first:\n\n" + "\n".join(rows)


def results_rows(m: dict) -> str:
    return "\n".join(f"| {b} | {v8} | {v71} |" for b, v8, v71 in m["rows"])


def _code(lines: list[str]) -> str:
    return "\n".join(f"# {x}" for x in lines)


def write(model: str, out: Path) -> None:
    m, v7 = MODELS[model], _v7(model)
    text = CARD.format(
        base=v7["base"], base_short=v7["base"].split("/")[-1], base_licence=v7["base_licence"],
        arch_tag=v7["arch_tag"], window=v7["window"], size=m["size"], repo=m["repo"],
        v7repo=v7["repo"], run=m["run"], verifier=m["verifier"], org=ORG, github=GITHUB, pkg=PACKAGE,
        v8_date=V8_DATE, about=m["about"].format(org=ORG), family=family(model),
        changes=m["changes"], qs_conv=_code(m["qs_conv"]), qs_halleck=_code(m["qs_halleck"]),
        qs_open=_code(m["qs_open"]), threshold=m["threshold"], veto=m["veto"],
        veto_text=m["veto_text"], speakers=m["speakers"], speakers_text=m["speakers_text"],
        int8_text=m["int8_text"], route_text=m.get("route_text", ""), pt_note=m.get("pt_note", ""),
        scope_row=f"| `ver_scope` | `{m['scope']}` | {m['scope_text']} |\n" if m.get("scope") else "",
        results_rows=results_rows(m), extra_notes=m.get("extra_notes", ""),
        cpu_short=m["cpu"][0], cpu_long=m["cpu"][1], limits=m["limits"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(text)
    # the guide: v8's section first, then v7's guide (outputs, interface and failure modes unchanged),
    # its examples importing this release's package
    docs = Path(__file__).resolve().parents[2] / "docs"
    v7guide = (docs / "v7-strengths-and-workarounds.md").read_text().replace(
        "(v7-stage-b.md)", f"({GITHUB}/blob/main/docs/v7-stage-b.md)").replace(V7_PACKAGE, PACKAGE)
    (out / "GUIDE.md").write_text((docs / "v8-guide-verifier.md").read_text().rstrip() + "\n\n---\n\n" + v7guide)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=list(MODELS) or None, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    write(a.model, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
