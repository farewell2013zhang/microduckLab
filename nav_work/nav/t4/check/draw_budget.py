import json,cv2,numpy as np
r=json.load(open('budget.json'))
cats=['in view','blocked/far','beyond reach','aim wrong (estimate)','aim ok, head/body lag','hold on empty spot']
cols=[(143,157,42),(154,154,154),(106,196,233),(81,111,231),(83,70,38),(162,94,142)]
W,Hh=1000,330; im=np.full((Hh,W,3),255,np.uint8); x0=200; sc=7.5
cv2.putText(im,'Follow-goal time by cause (truth): head lag <= 2 %, occlusion ~53 %',(10,22),0,0.6,(0,0,0),1)
for i,n in enumerate(r):
    y=50+i*55; x=x0
    cv2.putText(im,n,(5,y+25),0,0.45,(0,0,0),1)
    for c,col in zip(cats,cols):
        v=100*r[n][c]; w=int(v*sc); cv2.rectangle(im,(x,y),(x+w,y+38),col,-1)
        if v>=3: cv2.putText(im,'%.0f'%v,(x+w//2-8,y+25),0,0.5,(255,255,255),1)
        x+=w
for k,(c,col) in enumerate(zip(cats,cols)):
    xx=10+(k%3)*330; yy=240+(k//3)*30
    cv2.rectangle(im,(xx,yy),(xx+18,yy+18),col,-1); cv2.putText(im,c,(xx+25,yy+14),0,0.5,(0,0,0),1)
cv2.imwrite('t4_time_budget.png',im)
