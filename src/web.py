"""Local web page for the tray checker: python -m src.web"""

import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from src.tray import MAX_COUNT, check, load_model

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 10_000_000


class Handler(BaseHTTPRequestHandler):
    model = None

    def reply(self, status, body, kind='application/json'):
        if kind == 'application/json':
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        # Only these two files are served, so a request cannot reach other paths.
        path = urlsplit(self.path).path
        if path == '/':
            self.reply(200, (ROOT / 'src/web.html').read_bytes(), 'text/html; charset=utf-8')
        elif path == '/sample.png':
            self.reply(200, (ROOT / 'docs/demo/input.png').read_bytes(), 'image/png')
        else:
            self.reply(404, {'error': 'Không có trang này'})

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != '/check':
            return self.reply(404, {'error': 'Không có trang này'})
        try:
            target = int(parse_qs(url.query)['target'][0])
            size = int(self.headers['Content-Length'])
        except (KeyError, TypeError, ValueError):
            return self.reply(400, {'error': 'Thiếu ảnh hoặc số vòng cần có'})
        if not 0 < size <= MAX_BYTES:
            return self.reply(413, {'error': 'Ảnh rỗng hoặc lớn hơn 10 MB'})
        body = self.rfile.read(size)
        if not 1 <= target <= MAX_COUNT:
            return self.reply(400, {'error': f'Số vòng cần có phải từ 1 đến {MAX_COUNT}'})
        try:
            result = check(self.model, io.BytesIO(body), target)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            return self.reply(400, {'error': 'Không đọc được ảnh này'})
        self.reply(200, result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, default=ROOT / 'models/tray.json')
    cli.add_argument('--port', type=int, default=8018)
    args = cli.parse_args()
    Handler.model = load_model(args.model)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Open http://127.0.0.1:{server.server_port} (Ctrl+C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
