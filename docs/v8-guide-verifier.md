# kniv v8: the fact verifier, schema-free facts and where v8 differs from v7

v8 keeps v7.1's encoder and linguistic layer, retrains the knowledge layer
and adds two things: a **fact verifier** and **schema-free facts**. This part
of the guide covers them. The rest of the guide (from "kniv v7: strengths,
weaknesses and workarounds" on) applies to v8 unchanged: the same outputs,
the same `kniv_v7` package and the same failure modes, apart from those this
part says the verifier fixes.

## The verifier

Every candidate fact the relation step proposes is read a second time, in
its context, by a small adapter and head on the same encoder. It returns a
verdict (`supported`, `not_supported`, `negated`, `hypothetical`, `planned`,
`desired`, `questioned`, `reported`) and the probability that the text states
the fact. The fact's `verifier` field is that probability and `verdict` the
verdict; polarity and modality follow the verdict.

What it changes, against v7.1 of the same size on held-out short texts with
their own relation schemas: 14 to 24 points more precision at v7.1's recall
and 40 to 60% fewer false facts at that recall (each model card gives its
numbers). False facts on pairs with no relation, v7's main source of them
(section 3.2 below), are what the verifier is trained to reject.

### Its settings

All are attributes of the `Kniv` object, loaded from `calibration.json`
(`"verifier"`):

| attribute | default | what it does | to get more precision |
|---|---|---|---|
| `kniv.ver_threshold` | 0.6 | a fact the verifier reads is kept at probability >= this | raise it |
| `kniv.ver_veto` | 0 to 0.05 (see the card) | for the 96 built-in relations, the relation margin decides and the verifier only drops a fact below this probability | raise it (0.05 to 0.2) |
| `kniv.open_threshold` | 0.2 | schema-free facts are kept at probability >= this | raise it (at 0.6, a half to two thirds as many are kept, at precision 0.88 to 0.97 with two judges agreeing) |
| `kniv.ver_speakers` | `"verifier"` (tiny: `"margin"`) | `"margin"`: facts with a speaker argument skip the verifier | use `"verifier"` |

`Kniv(path, verifier=False)` turns the verifier off: v7.1-style decisions from
the relation margin alone, at v7.1's speed.

### When to lower or raise the threshold

- **Agent memory** (missing a fact costs more than storing a doubtful one):
  try 0.3 to 0.5, and keep `verifier` with the fact so a later step can weigh it.
- **Knowledge graphs, analytics** (a wrong fact costs more): try 0.7 to 0.9.
- **Your own relations.** The threshold is generic: the verifier was not
  tuned on your relation names. Check 50 facts of your own data at two or
  three thresholds before you fix one.

### What it does not fix

- **Missed facts.** The verifier only reads candidates; a fact the relation
  step does not propose stays missed (section 3.1).
- **Entity errors.** A fact between wrongly grouped or wrongly bounded
  entities can still be stated by the text and kept (sections 3.4, 5.2).
- **Cost.** The verifier pass is most of v8's extra time: about 2 to 6 times
  v7.1's CPU time, depending on size and text length (each card's speed table).

## Schema-free facts

With `open_facts=True`, (subject, predicate, object) facts are decoded by
rules from the parse, semantic roles and coreference, read by the verifier
and kept at `open_threshold`. Each carries the text's own predicate words
and the nearest relation of the built-in bank (`nearest_relation`, with a
similarity).

- Use them to discover what a text says before you fix a schema, or as a
  fallback where your schema has no relation for a statement.
- `nearest_relation` is a suggestion: it is often a related relation, not
  the right one. Map predicates to your schema yourself where it matters.
- They inherit the parse's errors: long coordinations, fragments and
  conversational ellipsis produce few or wrong facts.

## Where v8 is weaker than v7.1

Each card states its own; in brief:

- **Entity types you name.** xlarge-d is 3.2 (Few-NERD) and 1.9 (CrossNER)
  points under v7.1 xlarge-d; medium and large are 1.6 and 2.2 points under v7.1 on
  Few-NERD and level on CrossNER. Where typed entities matter more than
  facts, use xlarge-u or the v7.1 model of that size.
- **xlarge-u in conversations** finds more facts than v7.1 but keeps more
  wrong ones (precision 0.57 against 0.76 on templated business
  conversations). Raise `ver_threshold` for conversational memory.
- **tiny in natural conversations** is exact on very few; use a larger model
  for conversational memory.
- **Document relations** (Re-DocRED) are level with v7.1 or slightly under
  it (up to 1.2 points; each card gives its own), not better.

