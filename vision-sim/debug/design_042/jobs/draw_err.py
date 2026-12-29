"""draw_err.py NPZ JSONL OUT f1,f2,...: original | result (tracker mask green, truth outline red, tracker point cyan)."""
import sys, json, os, numpy as np, cv2
npz, jl, out = sys.argv[1], sys.argv[2], sys.argv[3]
frames = [int(a) for a in sys.argv[4].split(",")]
z = np.load(npz); R = [json.loads(l) for l in open(jl)]
noisy, has, tm, ta = z["noisy"], z["has_tracker_mask"], z["tracker_mask"], z["target_alone"]
seg_id, seg_t, tg = z["seg_id"], z["seg_type"], int(z["target_geom"])
rows = []
for f in frames:
    img = cv2.cvtColor(noisy[f], cv2.COLOR_RGB2BGR); res = img.copy()
    if has[f]:
        m = tm[f].astype(bool); res[m] = (0.5 * res[m] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    vis = ((seg_t[f] == 5) & (seg_id[f] == tg)).astype(np.uint8)
    cs, _ = cv2.findContours(vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(res, cs, -1, (0, 0, 255), 1)
    r = R[f]
    if r["u"] is not None:
        cv2.circle(res, (int(r["u"]), int(r["v"])), 5, (255, 255, 0), 2)
    e = r["bearing_err_deg"]
    cv2.putText(img, f"f{f} original", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(res, f"f{f} {r['state']} err={e and round(e, 1)} extra={r['mask_extra']} cover={r['mask_cover']}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    rows.append(np.hstack([img, np.full((img.shape[0], 4, 3), 255, np.uint8), res]))
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
pairs = [np.hstack(rows[i:i + 2]) if i + 1 < len(rows) else np.hstack([rows[i], np.zeros_like(rows[i])]) for i in range(0, len(rows), 2)]
cv2.imwrite(out, np.vstack(pairs)); print(out)
