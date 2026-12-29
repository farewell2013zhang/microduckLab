# t63 HANDOFF (T63 boundary-checked whole-object body, design 055 §113)
- 12-28 08:54 probes a-c (s300/hall s321 probe-only, s310 dev): final probe c = BC + anchor non-BC + no long-gap links for BC; ball clips hit 61->91, 0 false/spill. Dev round r1 started (q63d.sh r1 +BC).
- 12-28 13:07 dev r1 (BC): tw 1/9/271/29 (base 1/5/266/28), simdev =, dP 0/3/314/22 (base 0/4/308/21), dY visits 4 (base 5: y60c 467-477 S3 object dropped by pf after BC S3 growth at 475 changed its shape), s233 OK, 1647 ms/frame (t62 r1 same chunks 1715). r2 = GVER (growth kept only if grown outline verified) -> q63r2.sh (probe d + dev r2).
- 12-28 13:07 dev r1 (BC): tw 1/9/271/29 (base 1/5/266/28), simdev =, dP 0/3/314/22 (base 0/4/308/21), dY visits 4 (base 5: y60c 467-477 S3 object dropped by pf after BC S3 growth at 475 changed its shape), s233 OK, 1647 ms/frame (t62 r1 same chunks 1715). r2 = GVER (growth kept only if grown outline verified) -> q63r2.sh (probe d + dev r2).
- 12-28 16:58 r2 (GVER): tw 1/7/279/30 (base 1/5/266/28), simdev 0/22/133 (=), dP 0/3/309/21, dY 5 visits/36 (= base), s233 OK, 1630 ms/frame; probe d balls 61->69 (c was 91 without GVER). Final config = r2: NEW+S1+S2+S3+S4+OVX=0+CVR+BC (bc63 defaults, GVER=1). FINAL q63f.sh started -> logs/Q63F.DONE|FAIL.
- 12-29 00:43 FINAL DONE (q63f.sh): pooled T61e 5/261/122/12/3412/7.6 % -> T63 6/258/125/12/3468/7.4 %, hits +98/-42, s233 passes.
  NOT adopted (hits +1.6 %, segments +3). Report res/t63.md, table res/t63_main_table.md, design §113 appended (backup .bak_t63_2026-12-29).
  Videos draw/videos/ (2, avc1, 0 errors). Probe pictures draw/probe/. Cleanup: proto_cache, proto pkls, probe sets, dev dirs deleted.
  T63 COMPLETE.
