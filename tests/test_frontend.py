"""Runs tests/ui.html in a hidden Edge or Chrome. Skipped when neither is installed."""
import functools
import html
import os
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_browser():
    places = [Path(os.environ.get(v, "")) for v in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")]
    for place in places:
        for exe in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            if (place / exe).is_file():
                return str(place / exe)
    names = ("msedge", "google-chrome", "chromium", "chromium-browser", "chrome")
    return next((p for p in map(shutil.which, names) if p), None)


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}

    def log_message(self, *args):
        pass


class Frontend(unittest.TestCase):
    @unittest.skipUnless(find_browser(), "needs Edge or Chrome")
    def test_music_logic(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(ROOT)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/tests/ui.html"
        for _ in range(3):  # a busy computer can make the browser quit before it opens the page
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
                run = subprocess.run(
                    [find_browser(), "--headless", "--disable-gpu", "--no-first-run", f"--user-data-dir={profile}",
                     "--virtual-time-budget=10000", "--dump-dom", url],
                    capture_output=True, timeout=60,
                )
            found = re.search(r'<pre id="result">(.*?)</pre>', run.stdout.decode("utf-8", "replace"), re.S)
            if found:
                break
        result = html.unescape(found[1]) if found else f"no page: {run.stderr.decode('utf-8', 'replace')[-500:]}"
        self.assertTrue(result.startswith("OK"), result)


if __name__ == "__main__":
    unittest.main()
