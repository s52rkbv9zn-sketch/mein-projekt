"""KI-Hochrechnen und Säubern mit Real-ESRGAN (Modell „realesr-general-x4v3“, wie bei Upscale-Apps), ohne PyTorch.

Die Gewichte (GitHub-Release von Real-ESRGAN, nur Daten) werden sicher gelesen (torch_weights.py) und als ONNX-Netz gebaut,
gerechnet wird mit onnxruntime auf der CPU. Das Netz vergrößert 4-fach und entfernt dabei Rauschen und Kompressionsblöcke.
Mit „denoise“ wird zwischen dem normalen und dem stark entrauschenden Modell gemischt (0 = nur Details, 1 = sehr glatt).

    from realesrgan import upscale
    big = upscale(img_rgb, denoise=0.5)          # uint8 RGB, 4-fach so groß

Gewichte holen (einmalig, siehe fetch_models.sh): realesr-general-x4v3.pth, realesr-general-wdn-x4v3.pth nach MODELS.
"""
import os
import numpy as np

MODELS = os.environ.get('AI_MODELS', '/tmp/ai_models/')
_SESS = {}


def _build(denoise):
    import onnx
    from onnx import helper, TensorProto, numpy_helper
    from torch_weights import load_state_dict
    a = load_state_dict(os.path.join(MODELS, 'realesr-general-x4v3.pth'))['params']
    b = load_state_dict(os.path.join(MODELS, 'realesr-general-wdn-x4v3.pth'))['params']
    sd = {k: (1 - denoise) * a[k] + denoise * b[k] for k in a}
    nodes, inits = [], []
    x = 'x'
    i = 0
    while 'body.%d.weight' % i in sd:
        w = sd['body.%d.weight' % i]
        if w.ndim == 4:
            inits += [numpy_helper.from_array(w.astype(np.float32), 'w%d' % i), numpy_helper.from_array(sd['body.%d.bias' % i].astype(np.float32), 'b%d' % i)]
            nodes.append(helper.make_node('Conv', [x, 'w%d' % i, 'b%d' % i], ['c%d' % i], pads=[1, 1, 1, 1]))
            x = 'c%d' % i
        else:
            inits.append(numpy_helper.from_array(w.reshape(-1, 1, 1).astype(np.float32), 'p%d' % i))
            nodes.append(helper.make_node('PRelu', [x, 'p%d' % i], ['a%d' % i]))
            x = 'a%d' % i
        i += 1
    nodes.append(helper.make_node('DepthToSpace', [x], ['up'], blocksize=4, mode='CRD'))
    inits.append(numpy_helper.from_array(np.array([1, 1, 4, 4], np.float32), 'sc'))
    nodes.append(helper.make_node('Resize', ['x', '', 'sc'], ['base'], mode='nearest'))
    nodes.append(helper.make_node('Add', ['up', 'base'], ['y']))
    g = helper.make_graph(nodes, 'srvgg', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 3, None, None])],
                          [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 3, None, None])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)])
    m.ir_version = 9                                       # onnxruntime liest höchstens IR 13
    path = os.path.join(MODELS, 'realesr_general_x4v3_dn%02d.onnx' % int(round(denoise * 100)))
    onnx.save(m, path)
    return path


def _session(denoise):
    key = round(float(denoise), 2)
    if key not in _SESS:
        import onnxruntime as ort
        path = os.path.join(MODELS, 'realesr_general_x4v3_dn%02d.onnx' % int(round(key * 100)))
        if not os.path.exists(path):
            path = _build(key)
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 4
        _SESS[key] = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    return _SESS[key]


def upscale(img_rgb, denoise=0.5, tile=256, pad=12):
    """4-fach hochrechnen (Kacheln mit Überlappung, damit der Speicher klein bleibt)"""
    sess = _session(denoise)
    h, w = img_rgb.shape[:2]
    x = img_rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = np.zeros((3, h * 4, w * 4), np.float32)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
            ya, xa, yb, xb = max(0, y0 - pad), max(0, x0 - pad), min(h, y1 + pad), min(w, x1 + pad)
            r = sess.run(None, {'x': x[:, :, ya:yb, xa:xb]})[0][0]
            out[:, y0 * 4:y1 * 4, x0 * 4:x1 * 4] = r[:, (y0 - ya) * 4:(y0 - ya + y1 - y0) * 4, (x0 - xa) * 4:(x0 - xa + x1 - x0) * 4]
    return np.clip(out.transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
