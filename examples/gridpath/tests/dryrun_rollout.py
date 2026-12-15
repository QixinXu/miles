"""Dry run of gridpath_rollout.generate against a running sglang server (no training).

usage (inside the miles SIF, PYTHONPATH=/home/qixinx/miles):
  python examples/gridpath/tests/dryrun_rollout.py --url-port 30000 --streams data/train.jsonl --row 0 --turns 3
Checks the packed samples: loss mask covers model tokens only (tool responses / prompts are 0), the
token sequences end at the last model output, rewards (ACT level, WRITE improvement) and judge scores.
"""
import argparse, asyncio, json, os, sys
from types import SimpleNamespace
sys.path.insert(0, "/home/qixinx/miles")
from transformers import AutoTokenizer
from miles.rollout.base_types import GenerateFnInput
from miles.utils import http_utils
from miles.utils.types import Sample
from examples.gridpath import gridpath_rollout as R

ap = argparse.ArgumentParser()
ap.add_argument("--url-port", type=int, default=30000)
ap.add_argument("--streams", required=True)
ap.add_argument("--row", type=int, default=0)
ap.add_argument("--turns", type=int, default=3)
ap.add_argument("--eval", action="store_true")
ap.add_argument("--tokenizer", default="/data/user_data/qixinx/Qwen3.5-4B")
a = ap.parse_args()

args = SimpleNamespace(sglang_router_ip="127.0.0.1", sglang_router_port=a.url_port, seq_length=20480, use_tis=False,
                       get_mismatch_metrics=False, rollout_num_gpus=1, sglang_server_concurrency=64,
                       rollout_num_gpus_per_engine=1, use_distributed_post=False)
http_utils.init_http_client(args)
tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
row = [json.loads(l) for l in open(a.streams) if l.strip()][a.row]
row["metadata"]["turns"] = a.turns
seed = Sample(group_index=0, index=0, prompt=row["prompt"], metadata=row["metadata"])
inp = GenerateFnInput(state=SimpleNamespace(tokenizer=tok, args=args), sample=seed,
                      sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1}, evaluation=a.eval)
out = asyncio.run(R.generate(inp))
samples = out.samples
print(f"grid {row['prompt']} kind {row['metadata']['grid']['kind']} -> {len(samples)} samples")
for s in samples:
    md = s.metadata
    n_prompt = len(s.tokens) - s.response_length
    resp = s.tokens[n_prompt:]
    m = s.loss_mask
    assert len(m) == s.response_length == len(resp), (len(m), s.response_length, len(resp))
    trained = tok.decode([t for t, x in zip(resp, m) if x])
    untrained = tok.decode([t for t, x in zip(resp, m) if not x])
    print(f"--- {md['phase']} pos {md.get('trial_pos', md.get('rewrite_idx'))} reward {s.reward:.3f} tokens {len(s.tokens)} resp {s.response_length} "
          f"mask1 {sum(m)} status {s.status.value} level {md.get('level')} success {md.get('success')} end {md.get('end')} "
          f"format_ok {md.get('format_ok')} downstream {md.get('downstream_trial_pos')} explore {md.get('explore_score')}")
    if md["phase"] == "act":
        # an episode that hit the budget is budget + forced <|im_end|> long; seq_length truncation may cut that token
        assert resp[-1] == tok.convert_tokens_to_ids("<|im_end|>") or s.status.value == "truncated"
        assert "<tool_response>" not in trained and ("<tool_response>" in untrained or sum(m) == len(m))
        assert "<tool_call>" not in untrained
        print("    trained head:", repr(trained[:160]))
        print("    untrained head:", repr(untrained[:160]))
    else:
        print("    memory tail:", repr(trained[-300:]))
print("stream:", json.dumps(samples[0].metadata["gridpath_stream"]) if samples else None)
