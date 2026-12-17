"""Serve the demo with cross-origin isolation headers, which let
onnxruntime-web's WASM fallback use several threads.

    python web-demo/serve.py        # then open http://localhost:8000
"""
import functools
import http.server
import os
import sys


class Handler(http.server.SimpleHTTPRequestHandler):

    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'credentialless')
        super().end_headers()


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    root = os.path.dirname(os.path.abspath(__file__))
    handler = functools.partial(Handler, directory=root)
    print(f'serving {root} at http://localhost:{port}')
    http.server.ThreadingHTTPServer(('', port), handler).serve_forever()
