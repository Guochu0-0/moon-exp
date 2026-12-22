#!/opt/envs/wb/bin/python
"""Run E68's Git provenance queries outside the PRoot syscall tracer."""

import base64
import json
import os
from pathlib import Path
import socket
from socketserver import StreamRequestHandler, ThreadingUnixStreamServer
import subprocess
import sys


REPO = Path(__file__).resolve().parents[3]
GIT = "/usr/bin/git"
STATUS = ["status", "--porcelain", "--untracked-files=all", "--ignore-submodules=untracked", "--"]
QUERIES = (
    ["rev-parse", "HEAD"],
    ["status", "--porcelain", "--untracked-files=no"],
    STATUS + [".", ":(exclude,top)runs"],
    STATUS + [":(glob,top)runs/*/code/**", ":(glob,top)runs/*/configs/**"],
)


def allowed(args):
    command = args[1:] if args[:1] == ["--no-optional-locks"] else args
    return command[:2] == ["-C", str(REPO)] and command[2:] in QUERIES


class Handler(StreamRequestHandler):
    def handle(self):
        args = json.loads(self.rfile.readline(4096))
        if not allowed(args):
            self.wfile.write(b"null\n")
            return
        try:
            result = subprocess.run([GIT, *args], cwd=REPO, capture_output=True, timeout=240)
        except (OSError, subprocess.TimeoutExpired):
            self.wfile.write(b"null\n")
            return
        encoded = [result.returncode, base64.b64encode(result.stdout).decode(),
                   base64.b64encode(result.stderr).decode()]
        self.wfile.write(json.dumps(encoded).encode() + b"\n")


def client(args, path):
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
            channel.connect(path)
            channel.sendall(json.dumps(args).encode() + b"\n")
            with channel.makefile("rb") as reply:
                result = json.load(reply)
    except (OSError, ValueError):
        result = None
    if result is None:
        os.execv(GIT, [GIT, *args])
    code, stdout, stderr = result
    sys.stdout.buffer.write(base64.b64decode(stdout))
    sys.stderr.buffer.write(base64.b64decode(stderr))
    return code


if __name__ == "__main__":
    path = os.environ["E68_GIT_SOCKET"]
    if Path(sys.argv[0]).name == "git":
        raise SystemExit(client(sys.argv[1:], path))
    with ThreadingUnixStreamServer(path, Handler) as server:
        server.serve_forever()
