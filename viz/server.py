#!/usr/bin/env python3
"""
Simple HTTP server for the flight viewer.
Serves static files and flight JSON data.
"""

import http.server
import json
import os
import socketserver
import sys
from pathlib import Path

PORT = 8000

class FlightViewerHandler(http.server.SimpleHTTPRequestHandler):
    """Custom handler that serves files from the viz directory."""

    def __init__(self, *args, **kwargs):
        # Set directory to viz folder
        super().__init__(*args, directory=str(Path(__file__).parent), **kwargs)

    def end_headers(self):
        # Add CORS headers for local development
        self.send_header('Access-Control-Allow-Origin', '*')
        super().end_headers()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT

    with socketserver.TCPServer(("", port), FlightViewerHandler) as httpd:
        print(f"Flight Viewer server running at http://localhost:{port}")
        print("Press Ctrl+C to stop")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()
