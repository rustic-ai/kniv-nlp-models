# kniv v8: the fact verifier, schema-free facts and where v8 differs from v7

v8 builds on v7.1's encoder and linguistic layer, with a retrained knowledge
layer and two new features: a **fact verifier**, which checks each candidate
fact against its text, and **schema-free facts**, which capture statements
outside your schema. This part of the guide covers both. The rest of the
guide (from "kniv v7: strengths, weaknesses and workarounds" on) applies to
v8 unchanged: the same outputs, the same interface and the same failure
modes, except those this part says the verifier fixes. v8's package is
`kniv_v8`; v7's is `kniv_v7`, and it does not run v8 models.

## The verifier

The verifier reads every candidate fact the relation step proposes a second
time, in its context, with a small adapter and head on the same encoder. It
returns a verdict (`supported`, `not_supported`, `negated`, `hypothetical`,
`planned`, `desired`, `questioned`, `reported`) and the probability that the
text states the fact. The fact's `verifier` field holds that probability and
`verdict` the verdict; polarity and modality follow the verdict.

Against v7.1 of the same size, on held-out short texts with their own
relation schemas, the verifier adds 14 to 24 points of precision at v7.1's
recall and removes 40 to 60% of false facts at that recall (each model card
gives its numbers). It is trained to reject false facts on pairs with no
relation, which were v7's main source of them (section 3.2 below).

### Its settings

All are attributes of the `Kniv` object, loaded from `calibration.json`
(`"verifier"`):

| attribute | default | what it does | to get more precision |
|---|---|---|---|
| `kniv.ver_threshold` | 0.6 | a fact the verifier reads is kept at probability >= this | raise it |
| `kniv.ver_veto` | 0 to 0.05 (see the card) | for the 96 built-in relations, the relation margin decides and the verifier only drops a fact below this probability | raise it (0.05 to 0.2) |
| `kniv.open_threshold` | 0.2 | schema-free facts are kept at probability >= this | raise it (at 0.6, a half to two thirds as many are kept, at precision 0.88 to 0.97 with two judges agreeing) |
| `kniv.ver_speakers` | `"verifier"` (tiny: `"margin"`) | `"margin"`: facts with a speaker argument skip the verifier | use `"verifier"` |
| `kniv.ver_scope` (xlarge models) | `"all"` | which relations the verifier decides. `"all"`: every relation you name; `"conversation"`: every relation in a conversation, elsewhere the ones it was trained on; `"trained"`: only the ones it was trained on | use `"all"` |

`Kniv(path, verifier=False)` turns the verifier off and gives v7.1-style
decisions from the relation margin alone, at v7.1's speed.

### Relations the verifier was not trained on

The verifier was trained on a list of about 520 relation names. For a
relation outside that list it reads the description you pass with the
relation, so give new relations a one-sentence description.

On the two xlarge models the verifier decides these relations too
(`ver_scope` is `"all"`). Against deciding them from the relation margin,
that is more precise in business conversations and scores higher on business
relations in prose; on relations the model never trained on it trades recall
for precision (each xlarge card gives its numbers). With `"trained"` the
relation margin decides them (on xlarge-d, its second relation head), as in
v7.1. The four smaller models always work as `"trained"`.

### Choosing a threshold

- **Agent memory** (missing a fact costs more than storing a doubtful one):
  start at 0.3 to 0.5, and keep `verifier` with the fact so a later step can
  weigh it.
- **Knowledge graphs, analytics** (a wrong fact costs more): use 0.7 to 0.9.
- **Your own relations.** The default threshold is generic, since the
  verifier was not tuned on your relation names. Before you settle on one,
  check 50 facts from your own data at two or three thresholds.

### What the verifier leaves to other steps

- **Missed facts.** The verifier reads only the candidates the relation step
  proposes, so a fact it does not propose stays missed (section 3.1).
- **Entity errors.** When entities are wrongly grouped or bounded, a fact
  between them is still kept if the text states it (sections 3.4, 5.2).
- **Cost.** The verifier pass is most of v8's extra time: about 2 to 6 times
  v7.1's CPU time, depending on size and text length (each card's speed
  table). Where speed matters more than precision, turn it off with
  `verifier=False`.

## Schema-free facts

With `open_facts=True`, kniv also returns (subject, predicate, object) facts
that rules decode from the parse, semantic roles and coreference. The
verifier reads each one and keeps it at `open_threshold`. Each fact carries
the text's own predicate words and the nearest relation of the built-in bank
(`nearest_relation`, with a similarity).

- Use them to see what a text says before you fix a schema, or as a fallback
  for statements your schema has no relation for.
- Treat `nearest_relation` as a starting point: it is often a related
  relation rather than the right one, so map predicates to your schema
  yourself where it matters.
- They inherit the parse's errors: long coordinations, fragments and
  conversational ellipsis produce few or wrong facts.

## Choosing between v8 and v7.1

Each card gives its own numbers. In brief, these are the cases where another
model fits better:

- **Entity types you name.** Where typed entities matter more than facts,
  use xlarge-u or the v7.1 model of that size. xlarge-d is 2.6 (Few-NERD) and
  1.0 (CrossNER) points under v7.1 xlarge-d; medium and large are 1.6 and 2.2
  points under v7.1 on Few-NERD and level on CrossNER.
- **Relations the model never trained on** (xlarge models). The verifier
  keeps few wrong facts there and finds few of the true ones. Where recall
  on a new schema matters more, lower `ver_threshold`; on xlarge-u,
  `ver_scope = "trained"` also gives more recall, at lower precision.
- **tiny in natural conversations** gets very few facts exactly right; for
  conversational memory, use a larger model.
- **Document relations** (Re-DocRED) are level with v7.1 or slightly under
  it (up to 1.2 points; each card gives its own).
