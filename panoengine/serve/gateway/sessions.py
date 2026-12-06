# Copyright (c) Panocular AI.
#
# Session identity: which requests are one conversation, so the gateway sends them to
# one replica (fleet.py: a session sticks to its rendezvous winner while that replica is
# healthy and has room). `X-Session-ID` always names a session. With agent sessions on
# (cli.py), so do the headers coding agents send with every model request; the first of
# these a request carries names its session:
#   X-Claude-Code-Session-Id  Claude Code's session id. A subagent sends its parent's
#                             session id and its own X-Claude-Code-Agent-Id, which joins
#                             the session in the key: each agent has a prompt of its own,
#                             so parallel subagents gain nothing from their parent's
#                             replica and would pile up on it.
#                             (code.claude.com/docs/en/llm-gateway-protocol)
#   Thread-Id                 Codex CLI's thread id: one per agent thread (its
#                             Session-Id is the root thread's, shared by subagents).
#                             (github.com/openai/codex, codex-rs/codex-api/src/requests/headers.rs)
#   X-OpenCode-Session-Id     OpenCode's session id; OpenCode sends X-Session-Id too,
#                             which comes first. (github.com/anomalyco/opencode)
# Header names are matched without regard to case.

from __future__ import annotations

from collections.abc import Mapping

SESSION_HEADER = "X-Session-ID"
# (session header, the header naming an agent within that session, or None), in order.
AGENT_HEADERS: tuple[tuple[str, str | None], ...] = (
    ("X-Claude-Code-Session-Id", "X-Claude-Code-Agent-Id"),
    ("Thread-Id", None),
    ("X-OpenCode-Session-Id", None),
)


def session_of(headers: Mapping[str, str],
               agent_headers: tuple[tuple[str, str | None], ...] = ()) -> str | None:
    """The session a request with `headers` belongs to (see the module comment): its
    X-Session-ID, else the first of `agent_headers` it carries (with its agent's id when
    it names one); None when it names no session."""
    if explicit := headers.get(SESSION_HEADER):
        return explicit
    for name, agent in agent_headers:
        if session := headers.get(name):
            sub = headers.get(agent) if agent else None
            return f"{session}\0{sub}" if sub else session
    return None
