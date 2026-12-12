# Copyright (c) Panocular AI.
"""Score an OpenAI-compatible endpoint on a Verifiers taskset: ``python -m panoengine.eval``.

A thin, resumable wrapper around Verifiers' ``vf-run``, run wherever the engine image
runs and the endpoint is reachable::

    PF_EVAL_API_KEY=... python -m panoengine.eval \\
        --overlay ./my-overlay --taskset models.my_pkg.tasks \\
        --base-url https://host/v1 --model served-name --tasks 50 --tries 4

``--overlay`` is a directory holding ``models/<pkg>/`` (the code-overlay layout of
``examples/rl_tool_agent``); its packages are copied into the engine's ``models``
package, which is why that copy runs only inside a throwaway engine container. The
taskset module must export its own Harness next to the Taskset, as for ``kind: rl``.

Everything is pinned so that nothing but ``--base-url`` is contacted: the taskset's own
in-process harness, the local subprocess runtime, no Verifiers retries, and the key read
from ``--api-key-env``. Every request carries ``X-PanoFabric-Capture: off``.

``--out`` (default ``./eval-out``) holds:

- ``plan.json``: the taskset module, the planned ``[task.key, task.hash]`` pairs in index
  order, the tries per task and the config. Written before the first request; a rerun
  whose plan differs is refused.
- ``attempts/NNN/``: one ``vf-run`` run directory per start, with its full traces.
- ``tries.jsonl``: one row per try, merged over the attempts (``core.try_row``).
- ``eval.json``: the header (``core.header``), written at the end of every start.

Rerunning the same command with the same ``--out`` continues: a task is done once it has
``--tries`` tries that did not error; every other task is run again, whole.
"""
