import sys, types, numpy as np
sys.argv = ['x']
sys.path.insert(0, '/home/user/mein-projekt/projects/felix-bw')
import render_v14 as R
L = [('A',0,0.0,0.6),('B',0,0.6,0.567),('C',0,1.167,0.733),('D',0,1.9,0.633),('E',0,2.533,0.534),('F',0,3.067,0.866),('F2',0,3.933,0.467),('G',0,4.4,0.783),
     ('A',1,5.183,0.6),('B',1,5.783,0.567),('C',1,6.35,0.733),('D',1,7.083,0.633),('E',1,7.716,0.534),('F',1,8.25,0.866),('F2',1,9.116,0.467),('G',1,9.583,0.634)]
shots = [types.SimpleNamespace(i=i, slot=s, round=r, start=a, dur=d) for i, (s, r, a, d) in enumerate(L)]
def shot_at(t):
    for s in shots[::-1]:
        if t >= s.start: return s
rot_on, rot_off = [], []
for n in range(613):
    t = n / 60; s = shot_at(t)
    R.ROT_TR_ONLY = False; c0 = R.camera(t, s)
    R.ROT_TR_ONLY = True; c1 = R.camera(t, s)
    rot_on.append(c0[1]); rot_off.append(c1[1])
a, b = np.array(rot_on), np.array(rot_off)
print('acc rot v13 %.4f v14 %.4f (median), mean %.4f %.4f' % (np.median(np.abs(np.diff(a, 2))), np.median(np.abs(np.diff(b, 2))), np.mean(np.abs(np.diff(a, 2))), np.mean(np.abs(np.diff(b, 2)))))
d2 = np.abs(np.diff(b, 2)); idx = np.argsort(d2)[-12:]
print('größte v14:', ' '.join('%.2fs:%.3f' % ((i + 1) / 60, d2[i]) for i in sorted(idx)))
d2 = np.abs(np.diff(a, 2)); idx = np.argsort(d2)[-12:]
print('größte v13:', ' '.join('%.2fs:%.3f' % ((i + 1) / 60, d2[i]) for i in sorted(idx)))
tr = np.array([R.tr_env(n / 60) >= 1.0 for n in range(613)])[1:-1]
print('außerhalb Übergänge: mean acc v13 %.4f v14 %.4f | innen v13 %.4f v14 %.4f' % (np.abs(np.diff(a,2))[~tr].mean(), np.abs(np.diff(b,2))[~tr].mean(), np.abs(np.diff(a,2))[tr].mean(), np.abs(np.diff(b,2))[tr].mean()))
print('|rot| außerhalb max v14 %.3f, Anteil >0.05: %.1f%%' % (np.abs(b[1:-1][~tr]).max(), 100*np.mean(np.abs(b[1:-1][~tr])>0.05)))
