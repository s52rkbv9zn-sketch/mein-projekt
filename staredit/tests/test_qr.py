"""QR-Codes für Presets: selbst gebauter Encoder (gegen OpenCV gelesen), mehrteilige Codes, Teilen und Einlesen über
die Werkzeug-API, Erkennen von Video-Star-Codes (nur Nummer)."""
import random
import string

import cv2
import numpy as np
import pytest

from staredit import qr
from staredit.library import Library
from staredit.tools import Session, ToolError


@pytest.mark.parametrize('ver', [1, 2, 5, 7, 10, 14, 20, 27, 33, 40])
def test_encoder_reads_back(ver):
    rng = random.Random(ver)
    s = ''.join(rng.choice(string.ascii_letters + string.digits + ':/_-') for _ in range(qr.capacity(ver)))
    m = qr.encode(s)
    assert m.shape == (ver * 4 + 17,) * 2
    img = cv2.cvtColor(qr.to_image(m, scale=6), cv2.COLOR_RGB2BGR)
    assert s in qr.read_codes(img)


def test_pack_unpack_multipart_any_order():
    rng = random.Random(3)
    data = {'tracks': {'transform.scale': [[i / 50, round(rng.uniform(0.8, 1.6), 4), 'easeOut'] for i in range(400)]}}
    texts = qr.pack('anim', 'Zoom-Stöße', data)
    assert len(texts) > 1
    k, n, d = qr.unpack(list(reversed(texts)))
    assert (k, n, d) == ('anim', 'Zoom-Stöße', data)
    with pytest.raises(ValueError):
        qr.unpack(texts[:-1])


def test_share_and_import_through_tools(tmp_path):
    lib = Library(str(tmp_path / 'lib'))
    s = Session.new(lib, 'QR', 360, 640, 30)
    stack = [{'type': 'shake', 'on': True, 'mix': 1.0, 'params': {}}]
    s.call('save_preset', kind='stack', name='Mein Shake', data=stack)
    res = s.call('share_qr', kind='stack', name='Mein Shake')
    assert res['codes'] >= 1
    s.call('delete_preset', kind='stack', name='Mein Shake')
    out = s.call('import_qr', images=res['files'], name='Shake aus QR')
    assert out['kind'] == 'stack'
    assert s.presets.get('stack', 'Shake aus QR') == stack


def test_videostar_code_is_explained(tmp_path):
    lib = Library(str(tmp_path / 'lib'))
    s = Session.new(lib, 'VS', 360, 640, 30)
    img = qr.to_image(qr.encode('nN9Zfh5'), scale=8)
    p = tmp_path / 'vs.png'
    cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert qr.classify(qr.read_codes(str(p))) == 'videostar'
    with pytest.raises(ToolError, match='Video Star'):
        s.call('import_qr', images=str(p))
