import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

GREETING = os.getenv("GREETING", "Hello from Docker")
OUTPUT_FILE = Path(os.getenv("OUTPUT_FILE", "/data/wynik.txt"))
DURATION = int(os.getenv("DURATION", "0"))
PORT = os.getenv("PORT")


class GreetingHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = (GREETING + "\n").encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    print(GREETING, flush=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(GREETING + "\n", encoding="utf-8")
    print(f"Zapisano wiadomość do {OUTPUT_FILE}", flush=True)

    if PORT:
        print(f"Serwer HTTP nasłuchuje na porcie {PORT}", flush=True)
        HTTPServer(("0.0.0.0", int(PORT)), GreetingHandler).serve_forever()

    for elapsed in range(5, DURATION + 1, 5):
        time.sleep(5)
        print(f"{GREETING}, kontener działa od {elapsed} s", flush=True)


if __name__ == "__main__":
    main()
