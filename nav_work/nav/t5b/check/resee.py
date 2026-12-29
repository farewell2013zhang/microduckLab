"""check/resee.py: losses (in view -> out, inside follow goals) per config: count, duration quantiles, share re-seen
within 1 / 3 s, and the search label / act at the re-see frame; seconds aimed at a ToF cue and in-view within 3 s after."""
import json, numpy as np, collections
for tag, d in (("t5d", "t5/runs"), ("t5c2", "t5b/runs"), ("t5f", "t5b/runs")):
    D = []; lab = collections.Counter(); cue_s = 0; cue_hit = 0; cue_eps = 0
    for s in range(8, 14):
        for mv in "lu":
            W = []
            for l in open(f"{d}/{tag}_{mv}_s{s}.jsonl"):
                try: r = json.loads(l)
                except Exception: continue
                f = r.get("follow")
                if f: W.append((r["sim_t"], f))
            k0 = next(i for i, w in enumerate(W) if w[1].get("on")); W = W[k0:]
            t = np.array([w[0] for w in W]); iv = np.array([w[1]["in_view"] for w in W]); fol = np.array([w[1].get("kind") == "follow" for w in W])
            lb = [((w[1].get("srch") or {}).get("lbl")) for w in W]
            k = 1
            while k < len(W):
                if fol[k] and iv[k - 1] and not iv[k]:
                    j = k
                    while j < len(W) and not iv[j] and fol[j]: j += 1
                    if j < len(W) and iv[j]:
                        D.append(t[j] - t[k]); lab[(lb[j - 1], W[j - 1][1].get("act"))] += 1 if t[j] - t[k] > 1 else 0
                    k = j
                else: k += 1
            k = 0
            while k < len(W):
                if lb[k] == "cue":
                    j = k
                    while j < len(W) and lb[j] == "cue": j += 1
                    cue_eps += 1; cue_s += t[min(j, len(W) - 1)] - t[k]
                    e = j
                    while e < len(W) and t[e] - t[j - 1] < 3: e += 1
                    cue_hit += bool(iv[k:e].any())
                    k = j
                else: k += 1
    D = np.array(D)
    print(f"{tag}: re-seen losses {len(D)}, median {np.median(D):.2f} s, p75 {np.percentile(D,75):.1f}, <=1 s {np.mean(D<=1):.0%}, <=3 s {np.mean(D<=3):.0%}, >10 s {np.mean(D>10):.0%}; "
          f"cue episodes {cue_eps}, {cue_s/12:.0f} s/run, in view during or <=3 s after {cue_hit}/{cue_eps}")
    print("   re-see (>1 s losses) by (srch label, act):", lab.most_common(6))
