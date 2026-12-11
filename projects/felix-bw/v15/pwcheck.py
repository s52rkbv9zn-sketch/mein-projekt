import sys, numpy as np
W,H=1672,1080
K=np.diag([256.0/(int(W*0.8)//2*2),160.0/H,1.0])
D=np.load(sys.argv[1])['D']
cor=np.array([[0,0,1],[W,0,1],[0,H,1],[W,H,1]],float).T
mx=[]
for Di in D:
    Wf=np.linalg.inv(K)@Di@K
    p=Wf@cor
    mx.append(np.abs(p[:2]-cor[:2]).max())
mx=np.array(mx)
print('%s Rand px: Median %.1f  95%% %.1f  max %.1f  >20px %d' % (sys.argv[1], np.median(mx), np.percentile(mx,95), mx.max(), (mx>20).sum()))
