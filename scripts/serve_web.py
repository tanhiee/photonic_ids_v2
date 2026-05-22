"""
scripts/serve_web.py
=====================
Launches a lightweight local HTTP server serving the interactive Photonic RC-IDS
Visualizer dashboard on port 8000 and automatically opens it in the default browser.

Specifically resolves Windows MIME type mapping anomalies where CSS and JS files
might be served as 'text/plain' due to local registry overrides.
"""

from __future__ import annotations
import os
import sys
import socket
import webbrowser
from http.server import SimpleHTTPRequestHandler, HTTPServer

# Configure UTF-8 encoding for standard output
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Custom Handler to ensure proper MIME types on Windows
class PhotonicWebHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        # Prevent caching for live development/visualizing
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
        super().end_headers()
        
    def guess_type(self, path: str) -> str:
        # Explicitly enforce correct content types to bypass Windows Registry overrides
        if path.endswith(".js"):
            return "application/javascript"
        elif path.endswith(".css"):
            return "text/css"
        elif path.endswith(".html"):
            return "text/html"
        elif path.endswith(".png"):
            return "image/png"
        return super().guess_type(path)

def main() -> None:
    # Set the working directory to the web/ folder
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "web"))
    if not os.path.exists(root_dir):
        print(f"[Error] Directory not found: {root_dir}")
        sys.exit(1)
        
    os.chdir(root_dir)
    port = 8000
    
    # Try to acquire port 8000, increment if busy
    server_address = ('127.0.0.1', port)
    while True:
        try:
            server = HTTPServer(server_address, PhotonicWebHandler)
            break
        except OSError:
            print(f"  [Server] Port {port} is currently busy, trying {port + 1}...")
            port += 1
            server_address = ('127.0.0.1', port)

    url = f"http://127.0.0.1:{port}/index.html"
    print("=" * 70)
    print("  ★ Photonic RC-IDS — Interactive Web Visualizer Dashboard ★")
    print("=" * 70)
    print(f"  [Server] Active Directory : {root_dir}")
    print(f"  [Server] Hosting at        : {url}")
    print("  [Server] Status            : ONLINE")
    print("  [Server] Instruction       : Press Ctrl+C to terminate web server")
    print("=" * 70)

    # Launch browser
    try:
        webbrowser.open(url)
    except Exception as e:
        print(f"  [Browser] Could not auto-launch browser: {e}")
        print(f"  [Browser] Please manually open: {url}")

    # Start server
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  [Server] Shutting down Web Visualizer server. Goodbye!")
        server.server_close()
        sys.exit(0)

if __name__ == "__main__":
    main()
