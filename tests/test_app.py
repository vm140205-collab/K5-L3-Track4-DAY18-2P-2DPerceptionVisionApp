import io
import json
from pathlib import Path
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tray import check, load_model, render
from src.web import Handler

MODEL = load_model(ROOT / 'models/tray.json')
SAMPLE = ROOT / 'docs/demo/input.png'


def six_parts():
    photo = io.BytesIO()
    render(6, np.random.default_rng(1), 200, 10, 11).save(photo, 'PNG')
    return photo


class AppTest(unittest.TestCase):
    def setUp(self):
        for name, value in (('model', MODEL), ('log_message', lambda *args: None)):
            patcher = patch.object(Handler, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f'http://127.0.0.1:{server.server_port}'

    def post(self, body, target):
        with urlopen(f'{self.url}/check?target={target}', data=body) as reply:
            return json.load(reply)

    def test_more_than_four_regions_needs_review_for_every_target(self):
        for target in range(1, 5):
            self.assertEqual(check(MODEL, six_parts(), target),
                             {'count': None, 'target': target, 'status': 'review', 'difference': None})

    def test_web_gives_same_answer_as_check(self):
        for target in range(1, 5):
            self.assertEqual(self.post(SAMPLE.read_bytes(), target), check(MODEL, SAMPLE, target))
        self.assertEqual(self.post(six_parts().getvalue(), 4)['status'], 'review')

    def test_web_rejects_bad_input(self):
        sample = SAMPLE.read_bytes()
        for body, target in ((b'not an image', 3), (sample, 5), (sample, 'x'), (sample[:500], 3)):
            with self.subTest(target=target, size=len(body)):
                with self.assertRaises(HTTPError) as caught:
                    self.post(body, target)
                self.assertEqual(caught.exception.code, 400)
                caught.exception.close()

    def test_web_serves_only_known_files(self):
        with urlopen(self.url) as reply:
            self.assertIn('Kiểm khay', reply.read().decode())
        with self.assertRaises(HTTPError) as caught:
            urlopen(f'{self.url}/../REPORT.md')
        self.assertEqual(caught.exception.code, 404)
        caught.exception.close()


if __name__ == '__main__':
    unittest.main()
