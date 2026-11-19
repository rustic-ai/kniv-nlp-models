# uv run python -m v6.train.smoke_type_labels
"""--type-labels smoke: the entity-type path reproduces the init's label
embeddings, stays put when the shared label path moves, and is frozen."""
import sys, torch
from v6.train.gold_eval import load_run, CKPT_DIR, HF_REPO
from v6.train.model import V6Model
from v6.train.loop import _load_init
from pathlib import Path
torch.manual_seed(0)
ok = True
def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name); ok &= bool(cond)
run = "ettin-17m-s-s30-coref"
A, tok, spec, vocab, _ = load_run(run, HF_REPO, "cpu")
A.eval()
ck = torch.load(Path(CKPT_DIR) / run / "best.pt", map_location="cpu", weights_only=False)
cfg = ck["model_config"]
B = V6Model(spec.hf_id, {k: vocab.size(k) for k in vocab.labels}, pretrained=False,
            srl_mode=cfg.get("srl_mode", "joint"), phase2=True, p2_context=cfg.get("p2_context", 0),
            rel_adapter=cfg["rel_adapter"], rel_markers=True, rel_head=cfg["rel_head"],
            label_plain=cfg.get("label_plain", False), span_head=True,
            label_adapter=cfg["label_adapter"], span_match=cfg.get("span_match", "dot"),
            attn_implementation=spec.attn_implementation, trust_remote_code=spec.trust_remote_code,
            word_pool=cfg.get("word_pool", "first"), attr_head=cfg.get("attr_head", False),
            srl_pred_hidden=cfg.get("srl_pred_hidden", 0), srl_ctx=cfg.get("srl_ctx", 0),
            ner_lstm=cfg.get("ner_lstm", 0), rel_xattn_layers=cfg.get("rel_xattn_layers", 2),
            coref_adapter=cfg.get("coref_adapter", 0), ent_adapter=cfg.get("ent_adapter", 0),
            type_labels=True)
_load_init(B, str(Path(CKPT_DIR) / run / "best.pt"), vocab, relation="keep")
B.eval()
texts = ["person: a human being", "organization", "location: a place", "chemical compound",
         "a programming language", "political party", "music genre", "award"] * 2
enc = tok(texts, padding=True, return_tensors="pt")
with torch.no_grad():
    ea = A.label_embeddings(enc["input_ids"], enc["attention_mask"])
    et = B.label_embeddings(enc["input_ids"], enc["attention_mask"], "type")
    er = B.label_embeddings(enc["input_ids"], enc["attention_mask"], "rel")
check(f"type path equals the init's label path (max diff {(ea - et).abs().max():.2e})", torch.equal(ea, et))
check("rel path equals the init's label path", torch.equal(ea, er))
# the shared path moves (as training would); the type path must not
B.__dict__.pop("_label_cache", None)
with torch.no_grad():
    for prm in B.label_lora.B.values():
        prm.add_(torch.randn_like(prm) * 1e-2)
    for prm in B.label_enc.parameters():
        prm.add_(torch.randn_like(prm) * 1e-2)
    et2 = B.label_embeddings(enc["input_ids"], enc["attention_mask"], "type")
    er2 = B.label_embeddings(enc["input_ids"], enc["attention_mask"], "rel")
check("type path unchanged after the shared label path moves", torch.equal(et, et2))
check(f"rel path moved ({(er - er2).abs().max():.2e})", not torch.equal(er, er2))
check("type path adapter off after its pass", not B.type_label_lora.on and not B.label_lora.on)
# trainable selection of --train-scope relation leaves the type path frozen
trainable = ("rel_lora.", "relation.", "mix.relation.", "label_enc.", "span.", "mix.ent_span.",
             "label_lora.", "ent_lora.", "link_aux.", "ent.", "mix.ent.")
tl = [n for n, _ in B.named_parameters() if n.startswith("type_label_")]
check(f"type path parameters ({len(tl)}) outside the relation scope's trainable prefixes",
      tl and not any(n.startswith(trainable) for n in tl))
# training mode, with grad: the type path is used in forward and gets no gradient
B.train()
for n, p in B.named_parameters():
    p.requires_grad = n.startswith(trainable)
e = B.label_embeddings(enc["input_ids"], enc["attention_mask"], "type")
check("type embeddings carry no gradient under the relation scope", not e.requires_grad)
sys.exit(0 if ok else 1)
