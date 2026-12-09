# Copyright (c) Panocular AI.
#
# The relay: serving from machines that accept no inbound connections. Standard library
# only (the edge runs on a bare host). Clients connect to a public edge on 443; the edge
# reads the server name in their TLS ClientHello and hands each to an idle connection an
# agent next to the server holds open out to it, then copies bytes both ways without
# decrypting: TLS runs end to end between the client and the server.
#   protocol.py  control lines, tokens, SNI from a peeked ClientHello, the byte pipe
#   edge.py      python -m panoengine.serve.relay.edge
#   agent.py     python -m panoengine.serve.relay.agent, or a task in the gateway
