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

# Paths
VIZ_DIR = Path(__file__).parent
PROJECT_DIR = VIZ_DIR.parent
VIZ_DATA_DIR = PROJECT_DIR / "viz_data"


class FlightViewerHandler(http.server.SimpleHTTPRequestHandler):
    """Custom handler that serves files from the viz directory."""

    def __init__(self, *args, **kwargs):
        # Set directory to viz folder
        super().__init__(*args, directory=str(VIZ_DIR), **kwargs)

    def do_GET(self):
        # Handle API endpoints
        if self.path == "/api/flights":
            self.send_flight_list()
            return

        # Serve files from viz_data directory
        if self.path.startswith("/viz_data/"):
            file_path = PROJECT_DIR / self.path.lstrip("/")
            if file_path.exists() and file_path.is_file():
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                with open(file_path, "rb") as f:
                    self.wfile.write(f.read())
                return
            else:
                self.send_error(404, "File not found")
                return

        # Default: serve static files from viz directory
        super().do_GET()

    def send_flight_list(self):
        """Return list of available flight JSON files."""
        flights = []
        if VIZ_DATA_DIR.exists():
            for f in sorted(VIZ_DATA_DIR.glob("flight_*.json"), reverse=True):
                # Extract flight ID from filename
                flight_id = f.stem.replace("flight_", "")
                flights.append({
                    "id": flight_id,
                    "filename": f.name,
                    "path": f"/viz_data/{f.name}"
                })

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"flights": flights, "count": len(flights)}).encode())

    def end_headers(self):
        # Add CORS headers for local development
        self.send_header('Access-Control-Allow-Origin', '*')
        super().end_headers()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT

    with socketserver.TCPServer(("", port), FlightViewerHandler) as httpd:
        print(f"Flight Viewer server running at http://localhost:{port}")
        print(f"Serving viz_data from: {VIZ_DATA_DIR}")
        print("Press Ctrl+C to stop")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()
