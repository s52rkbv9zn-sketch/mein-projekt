"""kpiseg.py M.npz N0 : Kennzahlen ruhig (außerhalb der Übergänge) für ein Teilstück ab Bild N0"""
import sys, numpy as np
TR = [(0.53,11),(1.20,5),(2.42,9),(3.01,19),(3.87,5),(4.33,14),(5.16,6),(5.71,7),(6.38,5),(7.60,9),(8.19,19),(8.92,13),(9.51,14),(9.91,15)]
def kp(f, n0):
    d=np.load(f); M=d['raw'].reshape(-1,2,3)
    t=M[:,:,2]*1.25; z=((M[:,0,0]+M[:,1,1])/2-1)*100; r=np.degrees(np.arctan2(M[:,1,0],M[:,0,0]))
    v=np.linalg.norm(np.diff(t,2,axis=0),axis=1); az=np.abs(np.diff(z,2)); ar=np.abs(np.diff(r,2))
    n=len(v); tr=np.zeros(n,bool)
    for s,k in TR:
        a=int(round(s*60))-n0; lo=max(0,a-2); hi=min(n,a+k)
        if hi>0 and lo<n: tr[lo:hi]=True
    c=~tr
    return np.nanmedian(v[c]),np.nanmedian(az[c]),np.nanmedian(ar[c]),np.nanmedian(v),np.nanmedian(az),np.nanmedian(ar)
for f in sys.argv[1:-1]:
    print('%-28s ruhig v %.2f z %.3f r %.3f | alle v %.2f z %.3f r %.3f' % ((f[-28:],) + kp(f, int(sys.argv[-1]))))
