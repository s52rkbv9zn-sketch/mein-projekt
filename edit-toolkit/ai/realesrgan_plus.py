"""KI-Hochrechnen mit dem großen Foto-Modell RealESRGAN_x4plus (RRDBNet, 23 Blöcke), ohne PyTorch.

Deutlich schärfer und detailreicher als „realesr-general-x4v3“ (realesrgan.py), dafür ca. 20-mal langsamer.
Gut für einzelne Fotos (Wimpern, Haare, Haut). Gewichte: RealESRGAN_x4plus.pth (GitHub-Release v0.1.0 von
xinntao/Real-ESRGAN, nur Daten, sicher gelesen mit torch_weights.py) in $AI_MODELS.

    from realesrgan_plus import upscale
    big = upscale(img_rgb)          # uint8 RGB, 4-fach so groß
"""
import os

import numpy as np

MODELS = os.environ.get('AI_MODELS', '/tmp/ai_models/')
_SESS = {}


def _build(name='RealESRGAN_x4plus'):
    import onnx
    from onnx import helper, TensorProto, numpy_helper
    from torch_weights import load_state_dict
    sd = load_state_dict(os.path.join(MODELS, name + '.pth'))
    sd = sd.get('params_ema', sd.get('params', sd))
    nodes, inits = [], []
    cnt = [0]

    def uid(p):
        cnt[0] += 1
        return '%s_%d' % (p, cnt[0])

    def conv(x, key, act=True):
        w, b = key + '.weight', key + '.bias'
        inits.extend([numpy_helper.from_array(sd[w].astype(np.float32), w), numpy_helper.from_array(sd[b].astype(np.float32), b)])
        y = uid('c')
        nodes.append(helper.make_node('Conv', [x, w, b], [y], pads=[1, 1, 1, 1]))
        if act:
            z = uid('a')
            nodes.append(helper.make_node('LeakyRelu', [y], [z], alpha=0.2))
            return z
        return y

    def cat(xs):
        y = uid('cat')
        nodes.append(helper.make_node('Concat', xs, [y], axis=1))
        return y

    def scaled_add(a, b):          # a * 0.2 + b
        y, z = uid('m'), uid('s')
        nodes.append(helper.make_node('Mul', [a, 'k02'], [y]))
        nodes.append(helper.make_node('Add', [y, b], [z]))
        return z

    inits.append(numpy_helper.from_array(np.array(0.2, np.float32), 'k02'))

    def rdb(x, key):
        x1 = conv(x, key + '.conv1')
        x2 = conv(cat([x, x1]), key + '.conv2')
        x3 = conv(cat([x, x1, x2]), key + '.conv3')
        x4 = conv(cat([x, x1, x2, x3]), key + '.conv4')
        x5 = conv(cat([x, x1, x2, x3, x4]), key + '.conv5', act=False)
        return scaled_add(x5, x)

    feat = conv('x', 'conv_first', act=False)
    h = feat
    i = 0
    while 'body.%d.rdb1.conv1.weight' % i in sd:
        o = rdb(rdb(rdb(h, 'body.%d.rdb1' % i), 'body.%d.rdb2' % i), 'body.%d.rdb3' % i)
        h = scaled_add(o, h)
        i += 1
    body = conv(h, 'conv_body', act=False)
    s = uid('sum')
    nodes.append(helper.make_node('Add', [feat, body], [s]))
    inits.append(numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), 'sc2'))
    for k in ('conv_up1', 'conv_up2'):
        u = uid('up')
        nodes.append(helper.make_node('Resize', [s, '', 'sc2'], [u], mode='nearest'))
        s = conv(u, k)
    s = conv(s, 'conv_hr')
    y = conv(s, 'conv_last', act=False)
    nodes.append(helper.make_node('Identity', [y], ['y']))
    g = helper.make_graph(nodes, 'rrdb', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 3, None, None])],
                          [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 3, None, None])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)])
    m.ir_version = 9
    path = os.path.join(MODELS, name + '.onnx')
    onnx.save(m, path)
    return path


def _session(name='RealESRGAN_x4plus'):
    if name not in _SESS:
        import onnxruntime as ort
        path = os.path.join(MODELS, name + '.onnx')
        if not os.path.exists(path):
            path = _build(name)
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 4
        _SESS[name] = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    return _SESS[name]


def upscale(img_rgb, tile=192, pad=16, name='RealESRGAN_x4plus'):
    """4-fach hochrechnen in Kacheln mit Überlappung (name='RealESRGAN_x4plus_anime_6B' für gezeichnete Bilder)"""
    sess = _session(name)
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
