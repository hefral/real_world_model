#!/usr/bin/env python3
"""Optional zero-dependency local HTTP server for the offline 3D DOFBOT Web Workbench.

Note: `mujoco_sim/dataset/viewer.html` works directly via `file://` with ZERO server.
This script is provided for convenience when you prefer a local URL (`http://127.0.0.1:8765`)
or want to view the workbench from another machine on the same LAN (`--host 0.0.0.0`).
"""

from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
import webbrowser
from pathlib import Path


DATASET_DIR = Path(__file__).resolve().parent / "dataset"


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve DOFBOT offline 3D Web Workbench locally")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    if not (DATASET_DIR / "viewer.html").exists():
        raise FileNotFoundError(
            f"{DATASET_DIR / 'viewer.html'} not found. Run export_web_viewer.py first."
        )

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DATASET_DIR))

    class ReusableTCPServer(socketserver.TCPServer):
        allow_reuse_address = True

    url = f"http://{args.host}:{args.port}/viewer.html"
    print(f"[web_viewer] Serving {DATASET_DIR} at {url} (Ctrl+C to stop)")
    with ReusableTCPServer((args.host, args.port), handler) as httpd:
        if not args.no_open:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[web_viewer] Stopped.")


if __name__ == "__main__":
    main()
