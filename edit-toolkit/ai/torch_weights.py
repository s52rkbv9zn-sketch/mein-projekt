"""PyTorch-Gewichte (.pth / .pkl im Zip-Format von torch.save) ohne PyTorch lesen.

Sicher: der Unpickler lässt nur die wenigen Bausteine zu, die torch.save für Gewichte braucht (Tensor-Aufbau, Speichertypen,
OrderedDict). Alles andere bricht mit Fehler ab, es wird also kein fremder Code ausgeführt.

    from torch_weights import load_state_dict
    sd = load_state_dict('modell.pth')          # {'name': numpy-Array}
"""
import collections, pickle, zipfile
import numpy as np

_DTYPES = {'FloatStorage': np.float32, 'HalfStorage': np.float16, 'DoubleStorage': np.float64, 'LongStorage': np.int64,
           'IntStorage': np.int32, 'BoolStorage': np.bool_, 'ByteStorage': np.uint8, 'BFloat16Storage': None}


class _Storage:
    def __init__(self, name):
        self.name = name


def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
    arr, itemsize = storage
    n = int(np.prod(size)) if len(size) else 1
    if len(size) == 0:
        return arr[offset].copy()
    strides = tuple(s * itemsize for s in stride)
    view = np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size), strides=strides)
    return np.array(view, copy=True)


def _rebuild_parameter(data, requires_grad=False, hooks=None):
    return data


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix, self.cache = zf, prefix, {}

    def find_class(self, module, name):
        if module == 'collections' and name == 'OrderedDict':
            return collections.OrderedDict
        if module == 'torch._utils' and name == '_rebuild_tensor_v2':
            return _rebuild_tensor_v2
        if module == 'torch._utils' and name == '_rebuild_parameter':
            return _rebuild_parameter
        if module == 'torch' and name in _DTYPES:
            return _Storage(name)
        raise pickle.UnpicklingError('nicht erlaubt: %s.%s' % (module, name))

    def persistent_load(self, pid):
        kind, stype, key, location, numel = pid
        if key not in self.cache:
            dt = _DTYPES[stype.name]
            if dt is None:
                raise pickle.UnpicklingError('bfloat16 nicht unterstützt')
            raw = self.zf.read('%s/data/%s' % (self.prefix, key))
            self.cache[key] = (np.frombuffer(raw, dtype=dt), np.dtype(dt).itemsize)
        return self.cache[key]


def load_state_dict(path):
    zf = zipfile.ZipFile(path)
    pkl = [n for n in zf.namelist() if n.endswith('data.pkl')][0]
    prefix = pkl[:-len('/data.pkl')]
    import io
    obj = _Unpickler(io.BytesIO(zf.read(pkl)), zf, prefix).load()
    return obj
