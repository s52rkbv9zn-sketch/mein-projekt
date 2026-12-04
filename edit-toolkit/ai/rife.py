"""KI-Zwischenbilder mit RIFE v4.6 (wie „Optical Flow“/„Smooth Slowmo“ in Edit-Apps), ohne PyTorch.

Die vier Netz-Blöcke des Modells (IFNet v4.6, Gewichte flownet_v4.6.pkl aus dem GitHub-Release von vs-rife, nur Daten) werden
sicher gelesen (torch_weights.py) und als ONNX gebaut; das Verbinden der Blöcke (Verkleinern, Verschieben der Bilder entlang des
Bewegungsfelds, Mischen) läuft in numpy/OpenCV. Gerechnet wird mit onnxruntime auf der CPU.

    from rife import interpolate
    mid = interpolate(img0_rgb, img1_rgb, t=0.5)   # uint8 RGB, Bild zur Zeit t zwischen img0 (t=0) und img1 (t=1)

Gewichte holen (einmalig, siehe fetch_models.sh): flownet_v4.6.pkl nach MODELS.
"""
import os
import numpy as np
import cv2

MODELS = os.environ.get('AI_MODELS', '/tmp/ai_models/')
_SESS = None
_C = {0: 192, 1: 128, 2: 96, 3: 64}


def _build_block(sd, i):
    import onnx
    from onnx import helper, TensorProto, numpy_helper
    p = 'module.block%d.' % i
    nodes, inits = [], []

    def W(name, arr):
        inits.append(numpy_helper.from_array(arr.astype(np.float32), name))
        return name

    x = 'x'
    for j in (0, 1):                                            # conv0: zwei Faltungen mit Schritt 2 + LeakyReLU(0,2)
        nodes.append(helper.make_node('Conv', [x, W('c0w%d' % j, sd[p + 'conv0.%d.0.weight' % j]), W('c0b%d' % j, sd[p + 'conv0.%d.0.bias' % j])],
                                      ['c0_%d' % j], pads=[1, 1, 1, 1], strides=[2, 2]))
        nodes.append(helper.make_node('LeakyRelu', ['c0_%d' % j], ['r0_%d' % j], alpha=0.2))
        x = 'r0_%d' % j
    for j in range(8):                                          # 8 Rest-Blöcke: relu(conv(x) * beta + x)
        nodes.append(helper.make_node('Conv', [x, W('rw%d' % j, sd[p + 'convblock.%d.conv.weight' % j]), W('rb%d' % j, sd[p + 'convblock.%d.conv.bias' % j])],
                                      ['rc%d' % j], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node('Mul', ['rc%d' % j, W('beta%d' % j, sd[p + 'convblock.%d.beta' % j])], ['rm%d' % j]))
        nodes.append(helper.make_node('Add', ['rm%d' % j, x], ['ra%d' % j]))
        nodes.append(helper.make_node('LeakyRelu', ['ra%d' % j], ['rr%d' % j], alpha=0.2))
        x = 'rr%d' % j
    nodes.append(helper.make_node('ConvTranspose', [x, W('tw', sd[p + 'lastconv.0.weight']), W('tb', sd[p + 'lastconv.0.bias'])], ['t'],
                                  pads=[1, 1, 1, 1], strides=[2, 2]))
    nodes.append(helper.make_node('DepthToSpace', ['t'], ['y'], blocksize=2, mode='CRD'))
    cin = sd[p + 'conv0.0.0.weight'].shape[1]
    g = helper.make_graph(nodes, 'ifblock%d' % i, [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, cin, None, None])],
                          [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 6, None, None])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)])
    m.ir_version = 9
    path = os.path.join(MODELS, 'rife46_block%d.onnx' % i)
    onnx.save(m, path)
    return path


def _sessions():
    global _SESS
    if _SESS is None:
        import onnxruntime as ort
        sd = None
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 4
        _SESS = []
        for i in range(4):
            path = os.path.join(MODELS, 'rife46_block%d.onnx' % i)
            if not os.path.exists(path):
                if sd is None:
                    from torch_weights import load_state_dict
                    sd = load_state_dict(os.path.join(MODELS, 'flownet_v4.6.pkl'))
                path = _build_block(sd, i)
            _SESS.append(ort.InferenceSession(path, so, providers=['CPUExecutionProvider']))
    return _SESS


def _resize(a, f):
    """(C, H, W) bilinear um Faktor f (wie F.interpolate(..., align_corners=False))"""
    C, H, W = a.shape
    h, w = int(H * f), int(W * f)
    out = np.empty((C, h, w), np.float32)
    for c0 in range(0, C, 4):
        blk = a[c0:c0 + 4].transpose(1, 2, 0)
        r = cv2.resize(blk, (w, h), interpolation=cv2.INTER_LINEAR)
        out[c0:c0 + 4] = r.reshape(h, w, -1).transpose(2, 0, 1)
    return out


def _warp(img, flow, gx, gy):
    """img (3, H, W) an den Stellen (x + flow_x, y + flow_y) abtasten, Ränder fortsetzen"""
    mx = gx + flow[0]
    my = gy + flow[1]
    out = cv2.remap(img.transpose(1, 2, 0), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.transpose(2, 0, 1)


def interpolate(img0, img1, t=0.5, scales=(8, 4, 2, 1)):
    """Zwischenbild zur Zeit t (0..1) aus zwei Bildern (uint8 RGB gleicher Größe)"""
    sess = _sessions()
    H, W = img0.shape[:2]
    ph, pw = ((H - 1) // 128 + 1) * 128, ((W - 1) // 128 + 1) * 128
    a = np.zeros((3, ph, pw), np.float32)
    b = np.zeros((3, ph, pw), np.float32)
    a[:, :H, :W] = img0.transpose(2, 0, 1) / 255.0
    b[:, :H, :W] = img1.transpose(2, 0, 1) / 255.0
    gx, gy = np.meshgrid(np.arange(pw, dtype=np.float32), np.arange(ph, dtype=np.float32))
    ts = np.full((1, ph, pw), float(t), np.float32)
    flow = mask = None
    wa, wb = a, b
    for i, s in enumerate(scales):
        if flow is None:
            x = np.concatenate([a, b, ts], 0)
        else:
            x = np.concatenate([wa, wb, ts, mask], 0)
        xs = _resize(x, 1.0 / s)
        if flow is not None:
            xs = np.concatenate([xs, _resize(flow, 1.0 / s) / s], 0)
        tmp = sess[i].run(None, {'x': xs[None]})[0][0]
        tmp = _resize(tmp, s)
        fd, md = tmp[:4] * s, tmp[4:5]
        flow = fd if flow is None else flow + fd
        mask = md if mask is None else mask + md
        wa = _warp(a, flow[:2], gx, gy)
        wb = _warp(b, flow[2:4], gx, gy)
    m = 1.0 / (1.0 + np.exp(-mask))
    out = wa * m + wb * (1 - m)
    return np.clip(out[:, :H, :W].transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def flow_mask(img0, img1, t=0.5, scales=(8, 4, 2, 1)):
    """Nur das Bewegungsfeld (4 Kanäle: zu Bild 0 und zu Bild 1) und die Mischmaske (vor Sigmoid) zur Zeit t, in Bildgröße.
    Damit kann man das Zwischenbild auch aus größeren (z. B. per KI hochgerechneten) Fassungen derselben Bilder bauen: apply_flow."""
    sess = _sessions()
    H, W = img0.shape[:2]
    ph, pw = ((H - 1) // 128 + 1) * 128, ((W - 1) // 128 + 1) * 128
    a = np.zeros((3, ph, pw), np.float32)
    b = np.zeros((3, ph, pw), np.float32)
    a[:, :H, :W] = img0.transpose(2, 0, 1) / 255.0
    b[:, :H, :W] = img1.transpose(2, 0, 1) / 255.0
    gx, gy = np.meshgrid(np.arange(pw, dtype=np.float32), np.arange(ph, dtype=np.float32))
    ts = np.full((1, ph, pw), float(t), np.float32)
    flow = mask = None
    wa, wb = a, b
    for i, s in enumerate(scales):
        x = np.concatenate([a, b, ts], 0) if flow is None else np.concatenate([wa, wb, ts, mask], 0)
        xs = _resize(x, 1.0 / s)
        if flow is not None:
            xs = np.concatenate([xs, _resize(flow, 1.0 / s) / s], 0)
        tmp = _resize(sess[i].run(None, {'x': xs[None]})[0][0], s)
        fd, md = tmp[:4] * s, tmp[4:5]
        flow = fd if flow is None else flow + fd
        mask = md if mask is None else mask + md
        if i < len(scales) - 1:
            wa = _warp(a, flow[:2], gx, gy)
            wb = _warp(b, flow[2:4], gx, gy)
    return flow[:, :H, :W], mask[0, :H, :W]


def apply_flow(big0, big1, flow, mask):
    """Zwischenbild aus großen Fassungen (uint8 RGB, k-fach größer als die Bilder, aus denen flow/mask stammen)"""
    Hb, Wb = big0.shape[:2]
    k = Wb / float(flow.shape[2])
    fl = np.stack([cv2.resize(flow[c], (Wb, Hb), interpolation=cv2.INTER_LINEAR) * k for c in range(4)])
    m = cv2.resize(mask, (Wb, Hb), interpolation=cv2.INTER_LINEAR)
    m = (1.0 / (1.0 + np.exp(-m)))[..., None]
    gx, gy = np.meshgrid(np.arange(Wb, dtype=np.float32), np.arange(Hb, dtype=np.float32))
    w0 = cv2.remap(big0, gx + fl[0], gy + fl[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    w1 = cv2.remap(big1, gx + fl[2], gy + fl[3], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    return np.clip(w0 * m + w1 * (1 - m) + 0.5, 0, 255).astype(np.uint8)
