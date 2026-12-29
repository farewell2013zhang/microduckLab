import json,cv2
r=[json.loads(l) for l in open('videos_v2/approach_15hz_s0_v2.jsonl')]
ev=[(a['t'],a['state'],b['state']) for a,b in zip(r,r[1:]) if a['state']!=b['state']]; print('state changes',ev)
big=[(q['t'],round(q['bearing_err_deg'],1) if q['bearing_err_deg'] else None,q['score']) for q in r[::12] if q['state']=='track']; print(big)
# find frames with wrong lock
w=[i for i,q in enumerate(r) if q['bearing_err_deg'] and q['bearing_err_deg']>5]; print('wrong frames',w[:3],w[-3:],len(w))
print('window', [(q['t'],round(q['bearing_err_deg'],1),round(q['ghost_err_deg']['mirror'],1),round(q['gaze_err_deg'],1),q['score']) for q in [r[i] for i in w[::15]]])
c=cv2.VideoCapture('videos_v2/approach_15hz_s0_v2.mp4'); ims=[]
pick=[w[0]-3,w[0],w[0]+6,w[len(w)//3],w[2*len(w)//3],w[-1]] if w else []
for i in range(180):
    ok,f=c.read()
    if i in pick: ims.append(f)
if ims: cv2.imwrite('debug/approach.png',cv2.hconcat(ims))
