# Copyright (c) Panocular AI.
"""The gateway's TLS: serving HTTPS on its public port, and reaching its replicas over it.

Launched with a key and a certificate chain (PANOFABRIC_GATEWAY_TLS_KEY /
PANOFABRIC_GATEWAY_TLS_CHAIN, both PEM), the gateway serves TLS from its first bind.
The control plane may later push a newer chain for the same key (PUT /gateway/tls/chain,
admin token): `ServedCert.swap` builds a new context and every NEW handshake gets it,
through the listening context's `sni_callback`; connections already open keep theirs.
The key exists only in this process's memory and, for the instant the stdlib needs a
file to load it, in a private temporary directory.

Launched with a CA certificate (PANOFABRIC_GATEWAY_UPSTREAM_CA), a fleet's gateway
reaches its replicas over HTTPS and accepts a replica only by a certificate that CA
signed. It dials replicas by address, so it checks the CA, not a name: the CA belongs
to this one fleet and certifies only keys its own machines hold.
"""

from __future__ import annotations

import os
import ssl
import tempfile
from collections.abc import Mapping
from pathlib import Path

# The variables the control plane seals the gateway's TLS into (env-only, never argv).
TLS_KEY_ENV = "PANOFABRIC_GATEWAY_TLS_KEY"
TLS_CHAIN_ENV = "PANOFABRIC_GATEWAY_TLS_CHAIN"
UPSTREAM_CA_ENV = "PANOFABRIC_GATEWAY_UPSTREAM_CA"
# A pushed chain bigger than this is refused (a real one is a few KiB).
MAX_CHAIN_BYTES = 64 * 1024


def _write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def server_context(key_pem: str, chain_pem: str) -> ssl.SSLContext:
    """A server context serving `chain_pem` with `key_pem`. Raises ssl.SSLError when
    the chain is unreadable or is not for this key."""
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    with tempfile.TemporaryDirectory(prefix="pf-gateway-tls-") as d:  # mode 0700
        key, chain = Path(d) / "key.pem", Path(d) / "chain.pem"
        _write_private(key, key_pem)
        _write_private(chain, chain_pem)
        ctx.load_cert_chain(chain, key)
    return ctx


class ServedCert:
    """The certificate the gateway serves now, and the context it listens with."""

    def __init__(self, key_pem: str, chain_pem: str) -> None:
        self._key_pem = key_pem
        self.current = server_context(key_pem, chain_pem)
        self.listening = server_context(key_pem, chain_pem)
        self.listening.sni_callback = self._pick

    def _pick(self, conn: ssl.SSLObject, _name: str | None, _ctx: ssl.SSLContext) -> None:
        # Called for every handshake, a client sending no server name included.
        conn.context = self.current

    def swap(self, chain_pem: str) -> None:
        """Serve `chain_pem` from the next handshake on. Raises ssl.SSLError (and
        changes nothing) when it is not a chain for this gateway's key."""
        self.current = server_context(self._key_pem, chain_pem)


def upstream_context(ca_pem: str) -> ssl.SSLContext:
    """The client context for a fleet's replicas: certificates the run's CA signed,
    whatever the address (see the module docstring)."""
    ctx = ssl.create_default_context(cadata=ca_pem)
    ctx.check_hostname = False
    return ctx


def served_from(env: Mapping[str, str]) -> ServedCert | None:
    """The TLS the gateway was launched with, or None (neither variable set): it serves
    plain HTTP. Raises ValueError for only one of the two (a gateway asked for TLS
    never falls back to plain HTTP) and ssl.SSLError for a pair that does not match."""
    key, chain = env.get(TLS_KEY_ENV), env.get(TLS_CHAIN_ENV)
    if not key and not chain:
        return None
    if not key or not chain:
        raise ValueError(f"{TLS_KEY_ENV} and {TLS_CHAIN_ENV} go together: set both or neither")
    return ServedCert(key, chain)


def upstream_from(env: Mapping[str, str]) -> ssl.SSLContext | None:
    """The replicas' CA context, or None: they serve plain HTTP."""
    ca = env.get(UPSTREAM_CA_ENV)
    return upstream_context(ca) if ca else None
