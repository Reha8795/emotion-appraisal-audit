"""Emotion Mirror: a tiny local web app.

Type any first-person text; a local Ollama model returns the emotion AND the appraisal
reasons behind it (pleasantness, who's responsible, how much control), with a confidence.
Showcases the project's thesis: emotion comes from appraisal, and AI reads valence well
but reasons about cause/control less reliably.

  python -m appraisal_audit.mirror          # serves http://localhost:8000
"""
from __future__ import annotations

import json
import http.server
import socketserver
import urllib.request
from pathlib import Path

OLLAMA = "http://localhost:11434/v1/chat/completions"
MODEL = "llama3.1:8b"
PORT = 8000
PAGE = Path(__file__).resolve().parents[2] / "site" / "mirror.html"

SYSTEM = ("You analyze a short first-person text using appraisal theory. "
          "Return ONLY JSON.")
PROMPT = '''Analyze this first-person text using appraisal theory.

Text: "{text}"

Return ONLY this JSON:
{{
 "emotion": "<one word>",
 "pleasantness": <1-5>,
 "self_responsibility": <1-5>,
 "other_responsibility": <1-5>,
 "control": <1-5>,
 "reason": "<one plain sentence: why this emotion follows from the appraisals>"
}}'''


def analyze(text: str) -> dict:
    body = json.dumps({"model": MODEL, "temperature": 0,
                       "messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": PROMPT.format(text=text)}]}).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        content = json.load(r)["choices"][0]["message"]["content"]
    s, e = content.find("{"), content.rfind("}")
    return json.loads(content[s:e + 1])


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers()
            self.wfile.write(PAGE.read_bytes()); return
        self.send_error(404)

    def do_POST(self):
        if self.path != "/analyze":
            self.send_error(404); return
        n = int(self.headers.get("Content-Length", 0))
        text = json.loads(self.rfile.read(n)).get("text", "")
        try:
            out = analyze(text); code = 200
        except Exception as e:  # noqa
            out = {"error": str(e)[:200]}; code = 500
        payload = json.dumps(out).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *a):
        pass


def main():
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        print(f"Emotion Mirror running at http://localhost:{PORT}  (Ctrl+C to stop)")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
