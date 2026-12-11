"""postwarp.py IN.mp4 D.npz OUT.mp4 : Test der Stabilisierung am fertigen Video (Ganzbild-Warp je Bild, Lanczos, Rand wiederholt)"""
import sys, subprocess, numpy as np, cv2
W, H = 1672, 1080
K = np.diag([256.0 / (int(W * 0.8) // 2 * 2), 160.0 / H, 1.0])
D = np.load(sys.argv[2])['D']
dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', sys.argv[1], '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], stdout=subprocess.PIPE)
enc = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', '%dx%d' % (W, H), '-r', '60', '-i', '-',
                        '-c:v', 'libx264', '-crf', '10', '-preset', 'fast', '-pix_fmt', 'yuv420p', sys.argv[3]], stdin=subprocess.PIPE)
n = 0
while True:
    b = dec.stdout.read(W * H)
    if len(b) < W * H: break
    f = np.frombuffer(b, np.uint8).reshape(H, W)
    if n < len(D) and np.abs(D[n] - np.eye(3)).max() > 1e-7:
        Wf = np.linalg.inv(K) @ D[n] @ K
        f = cv2.warpAffine(f, Wf[:2], (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    enc.stdin.write(f.tobytes()); n += 1
enc.stdin.close(); enc.wait(); print('Bilder', n)
