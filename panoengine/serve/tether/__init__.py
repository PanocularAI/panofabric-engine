# Copyright (c) Panocular AI.
#
# The tether: serving from machines that accept no inbound connections. Standard library
# only (the edge runs on a bare host). Clients connect to a public edge on 443; the edge
# reads the server name in their TLS ClientHello and hands each to an idle connection an
# agent next to the server holds open out to it, then copies bytes both ways without
# decrypting: TLS runs end to end between the client and the server. (Not the
# checkpoint relay in panoengine/decentralized/relay.py, which streams weights to RL
# inference workers.)
#   protocol.py  control lines, tokens, SNI from a peeked ClientHello, the byte pipe
#   edge.py      python -m panoengine.serve.tether.edge
#   agent.py     python -m panoengine.serve.tether.agent, or a task in the gateway
