# T58 major / minor spill (minor58.py), fixed 2026-12-24 BEFORE any candidate was scored
A spill blob (lk51.leak_blobs: detected px outside the truth dilated 7x7, >= 30 px, half res 180x320) is MINOR when all hold:
- thin: band width = 2 x max(distance transform) - 1 <= 6 half px (T57 A-thin definition '<= 6 px'),
- along the outline: >= 60 % of its px within 6 half px of the truth mask (hugs the mover; a sliver sticking out away from it is not minor),
- colour: CIE76 dE (Lab, float) between the blob mean and the mean of the truth (mover) px within 6 px of it <= 12.
Else MAJOR. A frame is a minor spill frame if all its blobs are minor.
Calibration (T53n chunks, devscore58.py; the only frames looked at): s270 6859-6865 (user's example, A-thin): width 1-3, along 0.97-1.0,
dE 5.5-8.7 -> minor. Major references: s233 2561-2575 floor pocket dE 18.7-35 (widths 1.8-36, along 0.02-0.36); s271 8826-8827 (B, a 1 px strip
along the outline but a different colour) dE 24-30 -> major. dE 12 sits in the gap 8.7 .. 18.7 (closer to the minor side = conservative).
