"""List turn-1 episodes on adversarial grids (no memory yet) in the given runs."""
import json, sys
for spec in sys.argv[1:]:
    name, path = spec.split("=", 1)
    for line in open(path):
        r = json.loads(line)
        if r["turn"] != 1 or r["kind"] != "adversarial":
            continue
        subs = ",".join(("ok" if s["valid"] else s["reason"]) + (f"{s['length']}" if s["valid"] else "") for s in r["submissions"] if not s["implicit"])
        print(f"{name:10s} {r['grid']:8s} c{r['chain']} len0 {r['len0']} opt {r['oracle_len']} best {r['best_len']} longer {int(r['longer'])} end {r['end']:12s} calls {r['n_calls']:3d} tog {r['toggles']:3d} ctx {r['ctx_tokens']:6d} gen {r['gen_tokens']:6d} subs [{subs}]")
