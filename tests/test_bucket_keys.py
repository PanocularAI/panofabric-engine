"""Short-lived bucket keys from the control plane (an AWS role): fetched before the first
rclone call, fetched again when they run low, shared by every remote of the process, and
never shown in an error."""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from test_save_upload import RCLONE, needs_rclone

from panoengine import bucket

TOKEN = "run-token-not-for-logs"


class ControlPlane:
    """Answers GET /keys like controld's storage-credentials route."""

    def __init__(self, *, life_s: float = 3600.0, refuse: str | None = None):
        self.life_s = life_s
        self.refuse = refuse
        self.calls = 0
        plane = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                plane.calls += 1
                if self.headers.get("Authorization") != f"Bearer {TOKEN}" or plane.refuse:
                    body = json.dumps({"detail": plane.refuse or "bad token"}).encode()
                    self.send_response(403)
                else:
                    body = json.dumps({
                        "access_key_id": "AKIDTEST",
                        "secret_access_key": "short-lived-secret",
                        "session_token": f"session-{plane.calls}",
                        "expires_at": time.time() + plane.life_s,
                    }).encode()  # fmt: skip
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/keys"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def env(self, **more):
        return {"PF_CKPT_CREDENTIALS_URL": self.url, "PF_CKPT_CREDENTIALS_TOKEN": TOKEN, **more}


@pytest.fixture
def plane():
    bucket._SHARED_KEYS.clear()
    servers = []

    def make(**kw):
        servers.append(ControlPlane(**kw))
        return servers[-1]

    yield make
    for s in servers:
        s.server.shutdown()


def _env_dump(tmp_path):
    """A stand-in rclone that writes the keys it was given, one call per line."""
    out = tmp_path / "calls.jsonl"
    fake = tmp_path / "rclone"
    fake.write_text(
        "#!/usr/bin/env python3\nimport json, os\n"
        f"open({str(out)!r}, 'a').write(json.dumps({{k: v for k, v in os.environ.items() "
        "if k.startswith('RCLONE_CONFIG_')}) + '\\n')\n"
    )
    fake.chmod(0o755)
    return str(fake), out


def test_each_call_gets_the_fetched_keys_and_they_are_fetched_once(plane, tmp_path):
    cp = plane()
    fake, calls = _env_dump(tmp_path)
    first = bucket.Rclone("pfstore:b/p/w/r", binary=fake, env=cp.env())
    first.put_bytes(b"x", "a")
    bucket.Rclone("pfstore:b/p/w/src", binary=fake, env=cp.env()).put_bytes(b"x", "a")
    seen = [json.loads(line) for line in calls.read_text().splitlines()]
    assert seen == [{
        "RCLONE_CONFIG_PFSTORE_ACCESS_KEY_ID": "AKIDTEST",
        "RCLONE_CONFIG_PFSTORE_SECRET_ACCESS_KEY": "short-lived-secret",
        "RCLONE_CONFIG_PFSTORE_SESSION_TOKEN": "session-1",
    }] * 2  # fmt: skip
    assert cp.calls == 1


def test_keys_that_run_low_are_fetched_again(plane, tmp_path):
    cp = plane(life_s=bucket.REFRESH_S - 1)
    fake, calls = _env_dump(tmp_path)
    rclone = bucket.Rclone("pfstore:b/p/w/r", binary=fake, env=cp.env())
    rclone.put_bytes(b"x", "a")
    rclone.put_bytes(b"x", "b")
    tokens = [json.loads(line)["RCLONE_CONFIG_PFSTORE_SESSION_TOKEN"] for line in calls.open()]
    assert tokens == ["session-1", "session-2"]


def test_keys_still_valid_carry_on_while_the_control_plane_is_away(plane, tmp_path):
    cp = plane(life_s=bucket.REFRESH_S - 1)  # due a refresh, with half an hour left
    fake, calls = _env_dump(tmp_path)
    rclone = bucket.Rclone("pfstore:b/p/w/r", binary=fake, env=cp.env())
    rclone.put_bytes(b"x", "a")
    cp.refuse = "restarting"
    rclone.put_bytes(b"x", "b")
    rclone.put_bytes(b"x", "c")
    tokens = [json.loads(line)["RCLONE_CONFIG_PFSTORE_SESSION_TOKEN"] for line in calls.open()]
    assert tokens == ["session-1"] * 3
    assert cp.calls == 2  # one failed refresh, then a pause before the next


def test_keys_about_to_expire_are_not_used_when_the_refresh_fails(plane, tmp_path):
    cp = plane(life_s=bucket.KEEP_S - 1)
    fake, _ = _env_dump(tmp_path)
    rclone = bucket.Rclone("pfstore:b/p/w/r", binary=fake, env=cp.env())
    rclone.put_bytes(b"x", "a")
    cp.refuse = "run r has ended"
    with pytest.raises(bucket.UploadError, match="run r has ended"):
        rclone.put_bytes(b"x", "b")


def test_a_refusal_says_why_and_never_shows_the_token(plane, tmp_path):
    cp = plane(refuse="run r has ended")
    fake, calls = _env_dump(tmp_path)
    rclone = bucket.Rclone("pfstore:b/p/w/r", binary=fake, env=cp.env())
    with pytest.raises(bucket.UploadError, match=r"refused fresh bucket keys \(HTTP 403\)") as e:
        rclone.put_bytes(b"x", "a")
    assert "run r has ended" in str(e.value)
    assert TOKEN not in str(e.value)
    assert not calls.exists()  # rclone never ran


def test_without_the_url_rclone_inherits_the_env_as_it_is(tmp_path, monkeypatch):
    monkeypatch.setenv("RCLONE_CONFIG_PFSTORE_ACCESS_KEY_ID", "STATIC")
    fake, calls = _env_dump(tmp_path)
    bucket.Rclone("pfstore:b/p/w/r", binary=fake).put_bytes(b"x", "a")
    assert json.loads(calls.read_text())["RCLONE_CONFIG_PFSTORE_ACCESS_KEY_ID"] == "STATIC"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _NoListing:
    """In front of an S3 server, a missing object reads 403, not 404: what AWS answers a
    caller that may not list the whole bucket, as under a policy that lists one folder
    (a run's session policy, or the customer's own role policy)."""

    def __init__(self, upstream: int):
        class Handler(BaseHTTPRequestHandler):
            def _forward(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                conn = http.client.HTTPConnection("127.0.0.1", upstream)
                conn.request(self.command, self.path, body or None, dict(self.headers))
                resp = conn.getresponse()
                data = resp.read()
                key = urllib.parse.urlsplit(self.path).path.strip("/").partition("/")[2]
                if resp.status == 404 and self.command in ("GET", "HEAD") and key:
                    data = b"<Error><Code>AccessDenied</Code></Error>"
                    self.send_response(403)
                    self.send_header("Content-Type", "application/xml")
                    self.send_header("Content-Length", str(len(data)))
                else:
                    self.send_response(resp.status)
                    for k, v in resp.getheaders():
                        if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                            self.send_header(k, v)
                    # a HEAD's length is the object's, not this empty body's
                    length = resp.getheader("Content-Length") if self.command == "HEAD" else None
                    self.send_header("Content-Length", length or str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            do_GET = do_HEAD = do_PUT = do_POST = do_DELETE = _forward

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@contextlib.contextmanager
def _s3_server(tmp_path, monkeypatch, *, no_listing: bool = False):
    """`rclone serve s3` over tmp_path/s3 holding bucket `pfbucket`, taking the keys the
    stand-in control plane hands out; the pfstore remote points at it."""
    port = _free_port()
    root = tmp_path / "s3"
    (root / "pfbucket").mkdir(parents=True)
    server = subprocess.Popen(
        [RCLONE, "serve", "s3", str(root), "--auth-key", "AKIDTEST,short-lived-secret",
         "--addr", f"127.0.0.1:{port}", "--config", ""],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    proxy = _NoListing(port) if no_listing else None
    try:
        for _ in range(100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.05)
        for k, v in {
            "TYPE": "s3", "PROVIDER": "Other", "REGION": "us-east-1",
            "ENDPOINT": f"http://127.0.0.1:{proxy.port if proxy else port}",
        }.items():  # fmt: skip
            monkeypatch.setenv(f"RCLONE_CONFIG_PFSTORE_{k}", v)
        yield root / "pfbucket"
    finally:
        if proxy:
            proxy.server.shutdown()
        server.kill()


@needs_rclone
def test_an_upload_with_fetched_keys_reaches_an_s3_server(plane, tmp_path, monkeypatch):
    with _s3_server(tmp_path, monkeypatch) as root:
        rclone = bucket.Rclone("pfstore:pfbucket/ws/run", binary=RCLONE, env=plane().env())
        rclone.put_bytes(b'{"step": 1}', "step-1/manifest.json")
        assert rclone.read_json("step-1/manifest.json") == {"step": 1}
        assert (root / "ws" / "run" / "step-1" / "manifest.json").is_file()


@needs_rclone
def test_saving_never_needs_a_missing_object_to_read_404(plane, tmp_path, monkeypatch):
    with _s3_server(tmp_path, monkeypatch, no_listing=True) as root:
        rclone = bucket.Rclone("pfstore:pfbucket/ws/run", binary=RCLONE, env=plane().env())
        shard = tmp_path / "shard"
        shard.write_bytes(b"weights")
        rclone.put(shard, "step-2/__0_0.distcp")  # a new object
        rclone.put_bytes(b"{}", "step-2/.claim")
        assert rclone.sizes("step-2") == {"__0_0.distcp": 7, ".claim": 2}
        rclone.delete_dir("step-2")  # it has no manifest yet
        assert not (root / "ws" / "run" / "step-2").exists()
        # The resume and retention paths, on folders that are and are not there.
        assert rclone.complete("", "step", {"manifest.json"}) == []
        assert rclone.dirs("", "step") == []
        assert rclone.sizes("step-9") == {}
        for n in (3, 4, 5):
            rclone.put_bytes(b"{}", f"step-{n}/manifest.json")
        rclone.put_bytes(b"x", "step-6/__0_0.distcp")  # an upload that never finished
        assert rclone.complete("", "step", {"manifest.json"}) == [3, 4, 5]
        rclone.get("step-5", tmp_path / "fetched")
        assert (tmp_path / "fetched" / "manifest.json").read_bytes() == b"{}"
        rclone.prune("", "step", {"manifest.json"}, keep=2)
        assert rclone.dirs("", "step") == [4, 5, 6]


def test_a_long_call_gets_new_keys_and_the_time_they_last(plane):
    keys = plane()
    rclone = bucket.Rclone("pfstore:b/r", env=keys.env())
    rclone._env()
    assert 3290 < rclone.renew_keys() < 3300  # an hour, less five minutes
    assert keys.calls == 2  # although the first ones were as good as new
    keys.refuse = "restarting"
    assert 3290 < rclone.renew_keys() < 3300  # the current ones will do
    rclone._keys._expires = time.time() + 60
    with pytest.raises(bucket.UploadError, match="restarting"):
        rclone.renew_keys()


def test_keys_that_last_set_a_call_no_limit():
    assert bucket.Rclone("pfstore:b/r", env={}).renew_keys() == float("inf")
