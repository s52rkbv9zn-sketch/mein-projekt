"""Foto → Anime ohne PyTorch.

AnimeGANv2 (bryandlee/animegan2-pytorch: face_paint_512_v2/v1, paprika, celeba_distill): Gewichte .pt sicher gelesen,
Netz hier selbst als ONNX gebaut. AnimeGANv3 (TachibanaYoshino: Ghibli large, Hayao, Shinkai): fertige ONNX-Dateien.

    from anime import stil
    out = stil(img_bgr, 'face_paint_512_v2')       # uint8 BGR → uint8 BGR, gleiche Größe
Modelle liegen in $ANIME_MODELS (fetch_models.sh anime).
"""
import os
import numpy as np
import cv2
import onnx
from onnx import helper as H, numpy_helper as N, TensorProto as T
import onnxruntime as ort
from torch_weights import load_state_dict

V2 = ('face_paint_512_v2', 'face_paint_512_v1', 'paprika', 'celeba_distill')
_S = {}


def _dir():
    return os.environ.get('ANIME_MODELS', '.')


def baue_v2(pt, ziel):
    sd = load_state_dict(pt)
    nodes, init = [], []
    z = [0]

    def neu(p='t'):
        z[0] += 1
        return f'{p}{z[0]}'

    def k(a, n=None):
        n = n or neu('k')
        init.append(N.from_array(np.asarray(a), n))
        return n

    def op(t, ein, **at):
        o = neu()
        nodes.append(H.make_node(t, ein, [o], **at))
        return o
    eps, zwei = k(np.float32(1e-5)), k(np.float32(2))

    def conv(x, p, stride=1, groups=1):
        ein = [x, k(sd[p + '.weight'].astype(np.float32))]
        if p + '.bias' in sd:
            ein.append(k(sd[p + '.bias'].astype(np.float32)))
        ks = sd[p + '.weight'].shape[-1]
        return op('Conv', ein, kernel_shape=[ks, ks], strides=[stride, stride], group=groups)

    def gn(x, p):
        c = sd[p + '.weight'].shape[0]
        m = op('ReduceMean', [x], axes=[1, 2, 3], keepdims=1)
        d = op('Sub', [x, m])
        v = op('ReduceMean', [op('Mul', [d, d])], axes=[1, 2, 3], keepdims=1)
        n = op('Div', [d, op('Sqrt', [op('Add', [v, eps])])])
        return op('Add', [op('Mul', [n, k(sd[p + '.weight'].reshape(1, c, 1, 1).astype(np.float32))]), k(sd[p + '.bias'].reshape(1, c, 1, 1).astype(np.float32))])

    def cnl(x, p, stride=1, pad=(1, 1, 1, 1), groups=1):                # pad = links, rechts, oben, unten
        if any(pad):
            l, r, o, u = pad
            x = op('Pad', [x, k(np.int64([0, 0, o, l, 0, 0, u, r]))], mode='reflect')
        return op('LeakyRelu', [gn(conv(x, p + '.1', stride, groups), p + '.2')], alpha=0.2)

    def irb(x, p, ein, aus):
        b = ein * 2
        y = cnl(x, p + '.layers.0', pad=(0, 0, 0, 0))
        y = cnl(y, p + '.layers.1', groups=b)
        y = gn(conv(y, p + '.layers.2'), p + '.layers.3')
        return op('Add', [x, y]) if ein == aus else y

    def gross(x, wie):
        hw = op('Slice', [op('Shape', [wie]), k(np.int64([2])), k(np.int64([4]))])
        nc = op('Slice', [op('Shape', [x]), k(np.int64([0])), k(np.int64([2]))])
        return op('Resize', [x, '', '', op('Concat', [nc, hw], axis=0)], mode='linear', coordinate_transformation_mode='align_corners')
    p7, p3, pa = (3, 3, 3, 3), (1, 1, 1, 1), (0, 1, 0, 1)
    x = 'ein'
    x = cnl(x, 'block_a.0', pad=p7)
    x = cnl(x, 'block_a.1', 2, pa)
    halb = x = cnl(x, 'block_a.2')
    x = cnl(x, 'block_b.0', 2, pa)
    x = cnl(x, 'block_b.1')
    x = cnl(x, 'block_c.0')
    for i, (a, b) in enumerate(((128, 256), (256, 256), (256, 256), (256, 256)), 1):
        x = irb(x, f'block_c.{i}', a, b)
    x = cnl(x, 'block_c.5')
    x = gross(x, halb)
    x = cnl(cnl(x, 'block_d.0'), 'block_d.1')
    x = gross(x, 'ein')
    x = cnl(cnl(cnl(x, 'block_e.0'), 'block_e.1'), 'block_e.2', pad=p7)
    x = conv(x, 'out_layer.0')
    nodes.append(H.make_node('Tanh', [x], ['aus']))
    g = H.make_graph(nodes, 'animegan2', [H.make_tensor_value_info('ein', T.FLOAT, [1, 3, None, None])],
                     [H.make_tensor_value_info('aus', T.FLOAT, [1, 3, None, None])], init)
    m = H.make_model(g, opset_imports=[H.make_opsetid('', 17)], ir_version=9)
    onnx.checker.check_model(m)
    onnx.save(m, ziel)


def _sitzung(name):
    if name not in _S:
        p = os.path.join(_dir(), name + '.onnx')
        if not os.path.exists(p) and name in V2:
            baue_v2(os.path.join(_dir(), name + '.pt'), p)
        o = ort.SessionOptions()
        o.intra_op_num_threads = int(os.environ.get('ANIME_THREADS', os.cpu_count()))
        _S[name] = ort.InferenceSession(p, o, providers=['CPUExecutionProvider'])
    return _S[name]


def stil(img, name):
    """uint8 BGR beliebiger Größe → uint8 BGR im Anime-Stil (Kanten auf Vielfache von 32 gespiegelt ergänzt)"""
    h, w = img.shape[:2]
    H2, W2 = -(-h // 32) * 32, -(-w // 32) * 32
    x = cv2.copyMakeBorder(img, 0, H2 - h, 0, W2 - w, cv2.BORDER_REFLECT_101)
    x = x[..., ::-1].astype(np.float32) / 127.5 - 1
    s = _sitzung(name)
    n = s.get_inputs()[0].name
    if name in V2:
        y = s.run(None, {n: np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0].transpose(1, 2, 0)
    else:
        y = s.run(None, {n: x[None]})[0][0]
    y = np.clip((y + 1) * 127.5 + .5, 0, 255).astype(np.uint8)[:h, :w]
    return np.ascontiguousarray(y[..., ::-1])
