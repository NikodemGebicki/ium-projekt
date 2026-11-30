import functools
import os
import socket
import time
import urllib.parse
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

TRAIN_URL = os.environ["TRAIN_URL"]
RESULTS_DIR = os.environ["RESULTS_DIR"]
PORT = int(os.environ["PORT"])


def wait_for_train(url, attempts=30, delay=2):
    host = urllib.parse.urlparse(url).hostname
    for attempt in range(1, attempts + 1):
        try:
            ip = socket.gethostbyname(host)
            with urllib.request.urlopen(url, timeout=3) as response:
                first_lines = response.read().decode("utf-8").splitlines()[:2]
            print(f"[visualize] Usługa '{host}' widoczna w sieci compose pod adresem {ip}", flush=True)
            print(f"[visualize] Odpowiedź z {url}, próba {attempt}:", flush=True)
            for line in first_lines:
                print(f"[visualize]   {line}", flush=True)
            return True
        except OSError as error:
            print(f"[visualize] Próba {attempt}: '{host}' jeszcze niedostępny ({error})", flush=True)
            time.sleep(delay)
    return False


if __name__ == "__main__":
    if not wait_for_train(TRAIN_URL):
        raise SystemExit("[visualize] Usługa train nie odpowiedziała")
    handler = functools.partial(SimpleHTTPRequestHandler, directory=RESULTS_DIR)
    print(f"[visualize] Serwuję {RESULTS_DIR} na porcie {PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), handler).serve_forever()
