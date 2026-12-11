"""Kennzahlen v13 (Bewegungsschicht): Beschleunigung, Zacken, Schärfe nach Tempo. python3 rep13.py m_ref.npz m_v12.npz ..."""
import sys, numpy as np
TR = [(0.53,11),(1.20,5),(2.42,9),(3.01,19),(3.87,5),(4.33,14),(5.16,6),(5.71,7),(6.38,5),(7.60,9),(8.19,19),(8.92,13),(9.51,14),(9.91,15)]
def intr(n):
    m = np.zeros(n, bool)
    for s, k in TR:
        a = int(round(s*60)); m[max(0,a-1):a+k+1] = True
    return m
def stats(f, n=612):
    d = np.load(f); M = d['raw'].reshape(-1,2,3)[:n]; lap = d['lap'][:n+1]
    t = M[:,:,2]; z = ((M[:,0,0]+M[:,1,1])/2-1)*100; r = np.degrees(np.arctan2(M[:,1,0], M[:,0,0]))
    av = np.nanmedian(np.linalg.norm(np.diff(t,2,axis=0),axis=1)); az = np.nanmedian(np.abs(np.diff(z,2))); ar = np.nanmedian(np.abs(np.diff(r,2)))
    sv = np.linalg.norm(t[1:-1]-0.5*(t[:-2]+t[2:]),axis=1); sz = np.abs(z[1:-1]-0.5*(z[:-2]+z[2:]))
    sp = (sv>3)|(sz>1.55); tr = intr(len(t))[1:-1]
    spd = np.linalg.norm(t,axis=1)*1.25; L = lap[1:len(t)+1]
    calm = np.nanmedian(L[spd<1.5])
    b = [np.nanmedian(L[(spd>=a)&(spd<c)])/calm*100 for a,c in ((1.5,4),(4,8),(8,99))]
    nb = [int(((spd>=a)&(spd<c)).sum()) for a,c in ((1.5,4),(4,8),(8,99))]
    return av, az, ar, int(sp.sum()), int((sp&~tr).sum()), b, nb, np.where(sp&~tr)[0]+1
for f in sys.argv[1:]:
    av, az, ar, ns, no, b, nb, w = stats(f)
    print('%-12s acc v %.2f z %.3f r %.3f | Zacken %d (ausserh. %d) | Schaerfe %.0f/%.0f/%.0f %% (n %s)' % (f, av, az, ar, ns, no, *b, nb))
    if '-v' in sys.argv[0:1] or len(w) < 40: print('   ausserhalb:', ' '.join('%.2f' % (i/60) for i in w))
