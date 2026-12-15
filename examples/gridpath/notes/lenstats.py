import json, sys, statistics as st
def q(xs, p): xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))]
for spec in sys.argv[1:]:
    name, path = spec.split("=", 1)
    rows = [json.loads(l) for l in open(path) if l.strip()]
    n = len(rows); ctx = [r["ctx_tokens"] for r in rows]; gen = [r["gen_tokens"] for r in rows]
    exp0 = sum(1 for r in rows if not any(not s["implicit"] for s in r["submissions"]))
    w = [r["write_tokens"] for r in rows if r.get("write_tokens") is not None]
    wl = sum(1 for r in rows if r.get("write_finish") == "length")
    print(f"{name}|{n}|{st.mean(ctx)/1000:.1f}|{q(ctx,.5)/1000:.1f}|{q(ctx,.9)/1000:.1f}|{st.mean(gen)/1000:.1f}|"
          f"{100*sum(c>20480 for c in ctx)/n:.0f}|{100*sum(c>32768 for c in ctx)/n:.0f}|{100*sum(c>49152 for c in ctx)/n:.0f}|"
          f"{100*sum(r['end']=='budget' for r in rows)/n:.0f}|{100*exp0/n:.0f}|{100*sum(r['longer'] for r in rows)/n:.1f}|"
          + (f"{st.mean(w)/1000:.1f}|{q(w,.9)/1000:.1f}|{100*wl/len(w):.0f}" if w else "-|-|-"))
