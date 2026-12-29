# Independent review of iteration 025 design

Verdict: keep the carried mask; do not build as written.
Worst: a part still passes as a whole: on half a ball the highlight line moves with the target, so
the part's rim passes. Fix: compare the rim of mask+neighbour with mask alone.
Breaches: outer edge deciding alone, enclosure alone, topmost; unexplained "most", "several", "gradual";
no "why is it missing" path; size-change reasons omit occlusion and leaving frame.
Still open from 024: approaching object (vel has no scale); identity at acquisition; memory leaks via
_acquire, _maybe_switch, colours and recent_look; parallax under steps 3-5.
Step 3 lacks "fits neither" (legs, rolling, approach, pulsing light). Unknown is really out unless
enclosed. Target flow is self-confirming. Steps 3, 4, 5 are one comparison counted three times.
Step 5: tracker has no background layer; its median spans ~1 s. Step 6: ToF is one zone at centre.
Missed: floor between legs or in a hoop counted as inside; bounce/reversal gives no overlap; lagging
mask inherits a still tile; target stopping. "Same colour neighbour accepted" is wrong: flat motion
reads unknown; two objects parting has the same flaw.
Order: a carry+inherit, no memory change (wood_circle); b rim mask vs mask+neighbour (carpet_rolling);
c step 3 with "neither" (walker, tile_approach, pulsing); d memory gate. Defer 5, 6, parallax.
Cost: full-frame triple Canny, all-pairs pair_score, layer warps, GrabCut, LK, network are heavy;
mask-band tests are cheap. WiFi compression noise threatens small grey tests.
Not checked: videos, live runs, timings, network shadow behaviour.
