"""JSON schemas for structured annotator output, one per layer.

Design rule: **the annotator never re-tokenizes.** It receives an indexed
token list and must return exactly one entry per index. Length and range are
validated in :mod:`v6.annotate.base`; a mismatch is recorded as a hard
failure and never padded or coerced to a default label. Silent coercion is
how a corpus quietly fills with wrong labels that look clean.
"""
from __future__ import annotations

UPOS_TAGS = [
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
    "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X",
]

# UD English EWT deprel inventory (same list the v5 biaffine head uses).
DEPRELS = [
    "root", "acl", "acl:relcl", "advcl", "advcl:relcl", "advmod", "amod",
    "appos", "aux", "aux:pass", "case", "cc", "cc:preconj", "ccomp",
    "compound", "compound:prt", "conj", "cop", "csubj", "csubj:outer",
    "csubj:pass", "dep", "det", "det:predet", "discourse", "dislocated",
    "expl", "fixed", "flat", "goeswith", "iobj", "list", "mark", "nmod",
    "nmod:desc", "nmod:npmod", "nmod:poss", "nmod:tmod", "nsubj",
    "nsubj:outer", "nsubj:pass", "nummod", "obj", "obl", "obl:agent",
    "obl:npmod", "obl:tmod", "orphan", "parataxis", "punct", "reparandum",
    "vocative", "xcomp",
]

SRL_ROLES = [
    "ARG0", "ARG1", "ARG2", "ARG3", "ARG4",
    "ARGM-TMP", "ARGM-LOC", "ARGM-MNR", "ARGM-CAU", "ARGM-PRP", "ARGM-NEG",
    "ARGM-ADV", "ARGM-DIR", "ARGM-DIS", "ARGM-EXT", "ARGM-MOD", "ARGM-PRD",
    "ARGM-GOL", "ARGM-COM", "ARGM-REC",
]
SRL_TAGS = ["O", "V"] + [f"{p}-{r}" for r in SRL_ROLES for p in ("B", "I")]

# OntoNotes 5.0 18-type inventory — the schema v5's NER head was trained on.
NER_TYPES = [
    "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT",
    "WORK_OF_ART", "LAW", "LANGUAGE", "DATE", "TIME", "PERCENT", "MONEY",
    "QUANTITY", "ORDINAL", "CARDINAL",
]
NER_LABELS = ["O"] + [f"{p}-{t}" for t in NER_TYPES for p in ("B", "I")]


# Re-DocRED's relation inventory (96 Wikidata properties). Loaded lazily from
# the gold data so the enum is never a hand-copied list that can drift from
# what the benchmark actually contains.
def relation_names() -> list[str]:
    from .gold.redocred import relation_inventory
    return relation_inventory()[0]


def _array_of(items: dict, description: str) -> dict:
    return {"type": "array", "description": description, "items": items}


def _envelope(name: str, payload: dict) -> dict:
    """Wrap a payload in the strict-mode envelope the APIs require."""
    return {
        "name": name,
        "strict": True,
        "schema": {
            "type": "object",
            "properties": payload,
            "required": list(payload),
            "additionalProperties": False,
        },
    }


POS_SCHEMA = _envelope("pos_tags", {
    "tags": _array_of(
        {"type": "string", "enum": UPOS_TAGS},
        "One UPOS tag per input token, in order. Length must equal the "
        "number of input tokens.",
    ),
})

LEMMA_SCHEMA = _envelope("lemmas", {
    "lemmas": _array_of(
        {"type": "string"},
        "One lemma per input token, in order. Preserve the token's own "
        "casing conventions for proper nouns. Length must equal the number "
        "of input tokens.",
    ),
})

MORPH_SCHEMA = _envelope("morph_features", {
    "feats": _array_of(
        {"type": "string"},
        "One UD FEATS string per input token, in order, e.g. "
        "'Number=Sing|Person=3|Tense=Past'. Use '_' when the token has no "
        "features. Length must equal the number of input tokens.",
    ),
})

DEP_SCHEMA = _envelope("dependency_tree", {
    "arcs": _array_of(
        {
            "type": "object",
            "properties": {
                "head": {
                    "type": "integer",
                    "description": "1-indexed head token id; 0 for the "
                                   "sentence root.",
                },
                "rel": {"type": "string", "enum": DEPRELS},
            },
            "required": ["head", "rel"],
            "additionalProperties": False,
        },
        "One arc per input token, in order. Exactly one token must have "
        "head=0 and rel='root'. Length must equal the number of input tokens.",
    ),
})

SRL_SCHEMA = _envelope("srl_tags", {
    "tags": _array_of(
        {"type": "string", "enum": SRL_TAGS},
        "One BIO tag per input token, in order, for the single indicated "
        "predicate. The predicate token itself is tagged 'V'. Length must "
        "equal the number of input tokens.",
    ),
})

NER_SCHEMA = _envelope("ner_tags", {
    "tags": _array_of(
        {"type": "string", "enum": NER_LABELS},
        "One BIO tag per input token, in order, using the OntoNotes 5.0 "
        "entity types. Length must equal the number of input tokens.",
    ),
})

COREF_SCHEMA = _envelope("coref_clusters", {
    "clusters": _array_of(
        {
            "type": "array",
            "description": "One coreference chain: two or more mentions that "
                           "refer to the same entity.",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "integer",
                              "description": "1-indexed first token of the mention"},
                    "end": {"type": "integer",
                            "description": "1-indexed last token, inclusive"},
                },
                "required": ["start", "end"],
                "additionalProperties": False,
            },
        },
        "Coreference chains. Omit singletons — a chain needs at least two "
        "mentions. Mentions are contiguous token spans.",
    ),
})

# CLS: six ISO 24617-2-derived general-purpose communicative functions,
# flattened across dimensions. Multi-label — every function that applies
# fires, and the EMPTY SET is legal, meaning none applied (filler,
# stalling, fragments). There is deliberately no SKIP class: a label that
# means "no label" invites annotators to reach for it.
# See CLS_TAXONOMY.md, which is the annotation contract.
CLS_LABELS = ["Question", "Inform", "Directive", "Commissive",
              "Feedback", "Social"]

SENTIMENT_LABELS = ["positive", "negative", "neutral"]

CLS_SCHEMA = _envelope("cls_labels", {
    "labels": _array_of(
        {"type": "string", "enum": CLS_LABELS},
        "Every communicative function the sentence performs. Multi-label: "
        "return all that apply, and an empty list when none does.",
    ),
})

SENTIMENT_SCHEMA = _envelope("sentiment", {
    "sentiment": {"type": "string", "enum": SENTIMENT_LABELS,
                  "description": "Sentiment the sentence expresses."},
})

KEYWORDS_SCHEMA = _envelope("keywords", {
    "keywords": _array_of(
        {"type": "string"},
        "Salient terms for the window, drawn from its own wording. Between "
        "three and ten, ordered most to least salient.",
    ),
})


def rel_schema(names: list[str]) -> dict:
    """Relation schema, built against the inventory in use.

    The annotator emits only the triples that hold. Enumerating all
    E*(E-1) ordered pairs would be ~397 per document at Re-DocRED's mean of
    19.6 entities, against a mean of 34.9 true triples — two orders of
    magnitude of wasted output for a task whose answer is sparse.
    """
    return _envelope("relation_triples", {
        "triples": _array_of(
            {
                "type": "object",
                "properties": {
                    "h": {"type": "integer",
                          "description": "id of the HEAD (subject) entity"},
                    "t": {"type": "integer",
                          "description": "id of the TAIL (object) entity"},
                    "r": {"type": "string", "enum": names,
                          "description": "relation holding from head to tail"},
                },
                "required": ["h", "t", "r"],
                "additionalProperties": False,
            },
            "Every relation triple supported by the document. A pair of "
            "entities may hold several relations — emit one triple each. "
            "Return an empty list if no relation holds.",
        ),
    })


DISCOVER_SCHEMA = _envelope("relation_discovery", {
    "relations": _array_of(
        {
            "type": "object",
            "properties": {
                "name": {"type": "string",
                         "description": "short, reusable relation name, lowercase "
                                        "(e.g. 'works for', 'located in', 'depends on')"},
                "description": {"type": "string",
                                "description": "one sentence defining the relation in general terms"},
                "head_type": {"type": "string", "description": "kind of entity at the head"},
                "tail_type": {"type": "string", "description": "kind of entity at the tail"},
                "example": {"type": "string",
                            "description": "the head and tail as they appear in this passage, "
                                           "as 'head -> tail'"},
            },
            "required": ["name", "description", "head_type", "tail_type", "example"],
            "additionalProperties": False,
        },
        "The general types of relation between entities that this passage "
        "expresses. At most 15.",
    ),
})


BANKMERGE_SCHEMA = _envelope("relation_inventory", {
    "relations": _array_of(
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "canonical lowercase name, read head to tail"},
                "description": {"type": "string", "description": "one-sentence general definition"},
                "aliases": {"type": "array", "items": {"type": "string"},
                            "description": "proposed names merged into this one"},
                "head_type": {"type": "string"},
                "tail_type": {"type": "string"},
                "category": {"type": "string",
                             "description": "one of: person, social, organization, location, "
                                            "creative work, event, technical, business, "
                                            "preference and opinion, temporal, quantity, "
                                            "causal, part and type, other"},
                "inverse": {"type": "string",
                            "description": "name of this relation's inverse if it is also in the "
                                           "inventory, else empty"},
            },
            "required": ["name", "description", "aliases", "head_type", "tail_type",
                         "category", "inverse"],
            "additionalProperties": False,
        },
        "The consolidated inventory.",
    ),
})


MODALITIES = ["asserted", "hypothetical", "planned", "desired", "questioned", "reported"]
POLARITIES = ["positive", "negative"]


def kg_schema(type_names: list[str], relation_names: list[str]) -> dict:
    """The knowledge layer's teacher schema for one window: its sampled entity
    types and relations are enums, so the teacher cannot answer outside the
    schema it was given."""
    inner = {
        "entities": _array_of(
            {
                "type": "object",
                "properties": {
                    "id": {"type": "integer", "description": "this entity's id, numbered on from the participants"},
                    "type": {"type": "string", "enum": type_names},
                    "mentions": {"type": "array", "items": {
                        "type": "object",
                        "properties": {
                            "sentence": {"type": "integer", "description": "1-based sentence number"},
                            "text": {"type": "string", "description": "the mention exactly as written"},
                        },
                        "required": ["sentence", "text"], "additionalProperties": False}},
                },
                "required": ["id", "type", "mentions"], "additionalProperties": False,
            },
            "Every entity of the listed types, with every naming or describing mention (not pronouns).",
        ),
        "facts": _array_of(
            {
                "type": "object",
                "properties": {
                    "head": {"type": "integer"},
                    "relation": {"type": "string", "enum": relation_names},
                    "tail": {"type": "integer"},
                    "polarity": {"type": "string", "enum": POLARITIES},
                    "modality": {"type": "string", "enum": MODALITIES},
                    "holder": {"type": "integer",
                               "description": "entity id of who asserts or believes it; -1 for the author or narrator"},
                    "time": {"type": "integer",
                             "description": "id of the time entity it holds at, or -1"},
                    "evidence": {"type": "array", "items": {"type": "integer"},
                                 "description": "1-based numbers of the sentences that support it"},
                },
                "required": ["head", "relation", "tail", "polarity", "modality", "holder",
                             "time", "evidence"],
                "additionalProperties": False,
            },
            "Every listed relation the text states between two entities.",
        ),
    }
    return _envelope("knowledge", {"knowledge": {
        "type": "object", "properties": inner, "required": list(inner),
        "additionalProperties": False}})


KGJUDGE_SCHEMA = _envelope("fact_verdicts", {
    "verdicts": _array_of(
        {
            "type": "object",
            "properties": {
                "fact": {"type": "integer", "description": "the fact's number"},
                "supported": {"type": "boolean",
                              "description": "true if the passage states or clearly implies it, "
                                             "head to tail as the definition reads"},
            },
            "required": ["fact", "supported"], "additionalProperties": False,
        },
        "One verdict per listed fact.",
    ),
})


KGCAND_VERDICTS = ["supported", "not_supported", "negated", "hedged"]
KGCAND_SCHEMA = _envelope("candidate_verdicts", {
    "verdicts": _array_of(
        {
            "type": "object",
            "properties": {
                "fact": {"type": "integer", "description": "the fact's number"},
                "verdict": {"type": "string", "enum": KGCAND_VERDICTS,
                            "description": "supported: stated or clearly implied, head to tail as the "
                                           "definition reads; negated: the passage says it is not so; "
                                           "hedged: mentioned only as possible, planned, wished, asked "
                                           "or claimed without commitment; not_supported: otherwise"},
            },
            "required": ["fact", "verdict"], "additionalProperties": False,
        },
        "One verdict per listed fact.",
    ),
})


HEDGE_KINDS = ["hypothetical", "planned", "desired", "questioned", "reported"]
KGCANDK_SCHEMA = _envelope("candidate_verdicts", {
    "verdicts": _array_of(
        {
            "type": "object",
            "properties": {
                "fact": {"type": "integer", "description": "the fact's number"},
                "verdict": {"type": "string", "enum": KGCAND_VERDICTS,
                            "description": "supported: stated or clearly implied, head to tail as the "
                                           "definition reads; negated: the passage says it is not so; "
                                           "hedged: mentioned only as possible, planned, wished, asked "
                                           "or claimed without commitment; not_supported: otherwise"},
                "kind": {"type": "string", "enum": HEDGE_KINDS + ["none"],
                         "description": "for a hedged fact, how it is hedged; none otherwise"},
            },
            "required": ["fact", "verdict", "kind"], "additionalProperties": False,
        },
        "One verdict per listed fact.",
    ),
})


KGVAR_KINDS = ["negated", "reported", "planned", "desired", "questioned", "hypothetical"]
# D3 (v8 plan r2): the forms of M3 the six kinds above do not cover.
KGVAR4_KINDS = ["denied", "never", "no_longer", "might", "rumoured", "expected"]


def _kgvar_schema(kinds: list[str]) -> dict:
    return _envelope("fact_rewrites", {
        "variants": _array_of(
            {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": kinds},
                    "sentence": {"type": "string", "description": "the rewritten sentence"},
                    "source": {"type": "string",
                               "description": "for 'reported': the mention of who claims it, as written; else ''"},
                },
                "required": ["kind", "sentence", "source"], "additionalProperties": False,
            },
            "One rewrite per kind.",
        ),
    })


def _kgvarjudge_schema(kinds: list[str]) -> dict:
    return _envelope("rewrite_verdicts", {
        "verdicts": _array_of(
            {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": kinds},
                    "ok": {"type": "boolean", "description": "true if the rewrite expresses the fact with that status"},
                },
                "required": ["kind", "ok"], "additionalProperties": False,
            },
            "One verdict per rewrite.",
        ),
    })


KGVAR_SCHEMA = _kgvar_schema(KGVAR_KINDS)
KGVARJUDGE_SCHEMA = _kgvarjudge_schema(KGVAR_KINDS)
KGVAR4_SCHEMA = _kgvar_schema(KGVAR4_KINDS)
KGVARJUDGE4_SCHEMA = _kgvarjudge_schema(KGVAR4_KINDS)

KGSYN_SCHEMA = _envelope("synthetic_passage", {
    "passage": {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "the passage, 1-3 sentences"},
            "facts": _array_of(
                {
                    "type": "object",
                    "properties": {
                        "head": {"type": "string", "description": "the head mention exactly as written in the text"},
                        "relation": {"type": "string"},
                        "tail": {"type": "string", "description": "the tail mention exactly as written in the text"},
                    },
                    "required": ["head", "relation", "tail"], "additionalProperties": False,
                },
                "Every fact the passage states for the requested relations, one per list item.",
            ),
        },
        "required": ["text", "facts"], "additionalProperties": False,
    },
})


# W5 (business conversations): several short conversations per request, each with its turns and the facts it
# states, polarity and modality included (v6/bizconv_gen.py).
KGCONV_SCHEMA = _envelope("conversations", {
    "conversations": _array_of(
        {
            "type": "object",
            "properties": {
                "turns": _array_of(
                    {"type": "object",
                     "properties": {"speaker": {"type": "string", "enum": ["user", "assistant"]},
                                    "text": {"type": "string"}},
                     "required": ["speaker", "text"], "additionalProperties": False},
                    "the conversation's turns in order"),
                "facts": _array_of(
                    {"type": "object",
                     "properties": {
                         "head": {"type": "string", "description": "the head: 'user' or 'assistant' for a speaker, "
                                                                   "else the mention exactly as written"},
                         "relation": {"type": "string"},
                         "tail": {"type": "string", "description": "the tail mention exactly as written"},
                         "polarity": {"type": "string", "enum": ["positive", "negative"]},
                         "modality": {"type": "string", "enum": ["asserted", "hypothetical", "planned", "desired",
                                                                 "questioned", "reported"]},
                     },
                     "required": ["head", "relation", "tail", "polarity", "modality"], "additionalProperties": False},
                    "every fact the conversation states for the listed relations"),
            },
            "required": ["turns", "facts"], "additionalProperties": False,
        },
        "the conversations, in the order requested"),
})


# D2 (v8 plan r2): other names a user might give one relation.
KGPARA_SCHEMA = _envelope("relation_names", {
    "names": _array_of(
        {
            "type": "object",
            "properties": {
                "style": {"type": "string", "enum": ["described", "terse"]},
                "name": {"type": "string", "description": "the relation name, lower case"},
                "description": {"type": "string",
                                "description": "for 'described': a one-sentence definition; for 'terse': ''"},
            },
            "required": ["style", "name", "description"], "additionalProperties": False,
        },
        "Ten names: five described, five terse.",
    ),
})


SCHEMAS = {
    # The real kg schema is built per window (annotate/kg.py); this default
    # only lets the shared request builder start before it is replaced.
    "kg": kg_schema(["entity"], ["related to"]),
    "bankmerge": BANKMERGE_SCHEMA,
    "kgjudge": KGJUDGE_SCHEMA,
    "kgcand": KGCAND_SCHEMA,
    "kgcandk": KGCANDK_SCHEMA,
    "kgvar": KGVAR_SCHEMA,
    "kgvarjudge": KGVARJUDGE_SCHEMA,
    "kgvar4": KGVAR4_SCHEMA,
    "kgpara": KGPARA_SCHEMA,
    "kgvarjudge4": KGVARJUDGE4_SCHEMA,
    "kgsyn": KGSYN_SCHEMA,
    "kgconv": KGCONV_SCHEMA,
    "discover": DISCOVER_SCHEMA,
    "cls": CLS_SCHEMA,
    "sentiment": SENTIMENT_SCHEMA,
    "keywords": KEYWORDS_SCHEMA,
    "ner": NER_SCHEMA,
    "coref": COREF_SCHEMA,
    "pos": POS_SCHEMA,
    "lemma": LEMMA_SCHEMA,
    "morph": MORPH_SCHEMA,
    "dep": DEP_SCHEMA,
    "srl": SRL_SCHEMA,
}

# Which key inside the returned object holds the per-token array.
PAYLOAD_KEY = {
    "coref": "clusters",
    "ner": "tags",
    "pos": "tags", "lemma": "lemmas", "morph": "feats",
    "dep": "arcs", "srl": "tags", "rel": "triples",
    "cls": "labels", "sentiment": "sentiment", "keywords": "keywords",
    "discover": "relations", "bankmerge": "relations", "kg": "knowledge", "kgjudge": "verdicts", "kgcand": "verdicts", "kgcandk": "verdicts",
    "kgvar": "variants", "kgvarjudge": "verdicts", "kgsyn": "passage", "kgconv": "conversations",
    "kgvar4": "variants", "kgvarjudge4": "verdicts", "kgpara": "names",
}


_REL_SCHEMA_CACHE: dict | None = None


def schema_for(layer: str) -> dict:
    """Return the JSON schema for a layer.

    ``rel`` is built on first use because its enum comes from the gold data
    rather than a literal in this file.
    """
    global _REL_SCHEMA_CACHE
    if layer != "rel":
        return SCHEMAS[layer]
    if _REL_SCHEMA_CACHE is None:
        _REL_SCHEMA_CACHE = rel_schema(relation_names())
    return _REL_SCHEMA_CACHE
