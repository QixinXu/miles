"""Context tokens at the first explicit submit call, per episode (from saved full-context transcripts).
usage: python tokens_to_submit.py EPISODES_JSONL [N_SAMPLE]"""
import gzip, json, random, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/data/user_data/qixinx/Qwen3.5-4B", trust_remote_code=True)
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
random.Random(0).shuffle(rows)
rows = rows[: int(sys.argv[2]) if len(sys.argv) > 2 else 300]
first, longer_first = [], []
for r in rows:
    text = gzip.open(r["transcript"], "rt").read()
    i = text.find("<function=submit>")
    if i < 0:
        continue
    n = len(tok(text[:i], add_special_tokens=False)["input_ids"])
    first.append(n)
    # tokens at the first submit that made the path longer
    subs = [s for s in r["submissions"] if not s["implicit"]]
    for j, s in enumerate(subs):
        if s["valid"] and s["length"] and s["length"] > r["shown_len"]:
            pos = -1
            for _ in range(j + 1):
                pos = text.find("<function=submit>", pos + 1)
            longer_first.append(len(tok(text[:pos], add_special_tokens=False)["input_ids"]))
            break
def q(xs):
    xs = sorted(xs); return [xs[int(p * (len(xs) - 1))] for p in (0.1, 0.25, 0.5, 0.75, 0.9)] if xs else []
print(f"episodes sampled {len(rows)}; with an explicit submit {len(first)}")
print("context tokens at the first submit, p10/25/50/75/90:", q(first))
for b in (20480, 32768, 49152):
    print(f"  share of sampled episodes whose first submit comes before {b}: {sum(x < b for x in first) / len(rows):.2f}")
print(f"episodes with a longer valid submit {len(longer_first)}; tokens at that submit p10/25/50/75/90:", q(longer_first))
for b in (20480, 32768, 49152):
    print(f"  of those, share before {b}: {sum(x < b for x in longer_first) / max(1, len(longer_first)):.2f}")
