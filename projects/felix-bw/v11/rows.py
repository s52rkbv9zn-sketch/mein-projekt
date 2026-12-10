import sys, numpy as np
P=np.load(sys.argv[1]); R=np.load('s_ref.npy'); n0=int(round(float(sys.argv[2])*60)); st=int(sys.argv[3]) if len(sys.argv)>3 else 6
for i in range(0,len(P),st):
    print('%5.2f mean %5.1f %5.1f | mid %4.1f %4.1f | lap %4.0f %4.0f | d %5.1f %5.1f | >200 %4.1f %4.1f | >240 %4.1f %4.1f'%((n0+i)/60,P[i:i+st,0].mean(),R[n0+i:n0+i+st,0].mean(),P[i:i+st,4].mean()*100,R[n0+i:n0+i+st,4].mean()*100,P[i:i+st,2].mean(),R[n0+i:n0+i+st,2].mean(),P[i:i+st,1].mean(),R[n0+i:n0+i+st,1].mean(),P[i:i+st,5].mean()*100,R[n0+i:n0+i+st,5].mean()*100,P[i:i+st,6].mean()*100,R[n0+i:n0+i+st,6].mean()*100))
