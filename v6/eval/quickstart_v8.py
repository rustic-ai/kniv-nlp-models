"""v8 quick start on a release directory, fp32 and INT8, in a clean environment
(only onnxruntime, tokenizers, numpy): the card's conversation (and its
"with them?" variant) and the Halleck paragraph with a negated fact and open facts.

    <venv>/bin/python -I v6/eval/quickstart_v8.py <release directory>
"""
import sys

path = sys.argv[1]
sys.path.insert(0, path)
from kniv_v7 import Kniv  # noqa: E402

REL = [{"name": "lives in", "description": "the place where the head resides"},
       {"name": "employer", "description": "the organization the head works for"}]
TYPES = [{"name": "location"}, {"name": "organization"}, {"name": "person"}]
CONVS = {"there": "Nice, how long have you been there?", "with them": "Nice, how long have you been with them?"}


def show(w):
    for f in w["facts"]:
        print(" ", w["entities"][f["head"]]["text"], f["relation"], w["entities"][f["tail"]]["text"],
              f["polarity"], f["modality"], f.get("verifier"), f.get("verdict"))


for variant in (None, "int8"):
    kniv = Kniv(path, int8=variant == "int8")
    print(f"== {variant or 'fp32'}; verifier: {kniv.verifier is not None}, veto {kniv.ver_veto}, "
          f"threshold {kniv.ver_threshold}, speakers {kniv.ver_speakers}")
    for tag, reply in CONVS.items():
        print(f"  [{tag}]")
        show(kniv.analyse(turns=[("user", "I live in Berlin and work for Siemens."), ("assistant", reply)],
                          relations=REL, entity_types=TYPES)[0])
    print("  [Halleck]")
    w = kniv.analyse(
        "Henry Wager Halleck (January 16, 1815 – January 9, 1872) was a United States Army "
        "officer, scholar, and lawyer. He did not join the Confederate army.",
        relations=[{"name": "date of birth", "description": "date on which the subject was born"},
                   {"name": "date of death", "description": "date on which the subject died"},
                   {"name": "military branch", "description": "branch to which this person belongs"}],
        entity_types=[{"name": "person"}, {"name": "organization"}, {"name": "date"}], open_facts=True)[0]
    show(w)
    for f in w["open_facts"]:
        print("  open:", f["subject"]["text"], "|", f["predicate"]["text"], "|", f["object"]["text"], f["polarity"],
              f["verifier"], "->", f["nearest_relation"]["name"])
