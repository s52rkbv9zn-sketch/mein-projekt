"""shotkpi.py N0 M.npz... : ruhige Kennzahlen je Shot (+ lag1 der x-Beschleunigung) für Stücke ab Bild N0 (Vollvideo: 0)"""
import sys, numpy as np
TR = [(0.53,11),(1.20,5),(2.42,9),(3.01,19),(3.87,5),(4.33,14),(5.16,6),(5.71,7),(6.38,5),(7.60,9),(8.19,19),(8.92,13),(9.51,14),(9.91,15)]
ST=[0,0.6,1.167,1.9,2.533,3.067,3.933,4.4]; L=311/60; names='A B C D E F F2 G'.split()
b=[(n+('2' if r else ''), s+r*L) for r in (0,1) for n,s in zip(names,ST)]+[('end',613/60)]
n0=int(sys.argv[1])
tr=np.zeros(700,bool)
for s,k in TR:
    a=int(round(s*60)); tr[max(0,a-2):a+k]=True
for f in sys.argv[2:]:
    d=np.load(f); M=d['raw'].reshape(-1,2,3)
    t=M[:,:,2]*1.25; z=((M[:,0,0]+M[:,1,1])/2-1)*100; r=np.degrees(np.arctan2(M[:,1,0],M[:,0,0]))
    A=[np.linalg.norm(np.diff(t,2,axis=0),axis=1),np.abs(np.diff(z,2)),np.abs(np.diff(r,2))]
    ax=np.diff(t[:,0],2)
    out=[]
    for (n,s),(_,e) in zip(b[:-1],b[1:]):
        a0,a1=int(round(s*60))-n0,int(round(e*60))-n0
        idx=np.arange(len(ax)); m=(idx>=a0)&(idx<a1)&~tr[np.clip(idx+n0,0,699)]&np.isfinite(ax)
        if m.sum()<5: continue
        lc=np.corrcoef(ax[m][:-1],ax[m][1:])[0,1]
        out.append('%s %.2f/%.3f/%.3f lag %.2f' % (n, np.median(A[0][m]), np.median(A[1][m]), np.median(A[2][m]), lc))
    print(f[-18:], ' | '.join(out))
