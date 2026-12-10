"""evalp.py NAME T0 : Teilstück gegen Vorlage und v11 (Fenster-Bewegung, Schärfe-Varianten, Lichter)"""
import sys, numpy as np
TR=[(0.53,11),(1.20,5),(2.42,9),(3.01,19),(3.87,5),(4.33,14),(5.16,6),(5.71,7),(6.38,5),(7.60,9),(8.19,19),(8.92,13),(9.51,14),(9.91,15)]
nm, t0 = sys.argv[1], float(sys.argv[2]); n0 = int(round(t0*60))
P = np.load('s_%s.npy'%nm); LP = np.load('l_%s.npy'%nm); n1 = n0+len(P)
R = np.load('s_ref.npy')[n0:n1]; V = np.load('s_v11.npy')[n0:n1]
LR = np.load('l_ref.npy')[n0:n1]; LV = np.load('l_v11.npy')[n0:n1]
n = len(P); tr = np.zeros(n, bool)
for t, L in TR:
    i = int(round(t*60))-n0; tr[max(0,i):max(0,i+L)] = True
print('Fenster d:  t    ref   v11   v12')
for k in range(int(np.ceil(t0*4)), int((n1/60)*4)):
    a, b = int(k*15)-n0, int(k*15)-n0+15
    if a < 1 or b > n: continue
    print('        %5.2f %5.1f %5.1f %5.1f' % (k/4, R[a:b,1].mean(), V[a:b,1].mean(), P[a:b,1].mean()))
for name, S_, L_ in (('ref', R, LR), ('v11', V, LV), ('v12', P, LP)):
    d = S_[:,1]; c = (~tr)&(d<4); m = (~tr)&(d>=4)
    f = lambda x, k: x[k].mean() if k.any() else float('nan')
    print('%s lap raw %3.0f/%3.0f/%3.0f med3 %3.0f/%3.0f/%3.0f 470 %3.0f/%3.0f/%3.0f | Mittel %4.1f mid %4.1f%% >200Ü %4.1f%% >240 %4.2f%% <3 %d d>12 %d' % (
        name, f(L_[:,0],c), f(L_[:,0],m), f(L_[:,0],tr), f(L_[:,4],c), f(L_[:,4],m), f(L_[:,4],tr), f(L_[:,2],c), f(L_[:,2],m), f(L_[:,2],tr),
        S_[:,0].mean(), S_[:,4].mean()*100, f(S_[:,5],tr)*100, S_[:,6].mean()*100, (S_[:,0]<3).sum(), (d[1:]>12).sum()))
