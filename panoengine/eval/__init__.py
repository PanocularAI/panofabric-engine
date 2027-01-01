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
taskset module must export its own Harness next to the Taskset, as for ``kind: rl``, and
no Env of its own (single-agent tasksets only).

The model calls go to ``--base-url`` only, with the key read from ``--api-key-env``:
the taskset's own in-process harness, the local subprocess runtime and no Verifiers
retries are pinned, and every request carries ``X-PanoFabric-Capture: off``. What the
taskset's own code contacts is up to it; a Verifiers judge it configures keeps the
endpoint configured for that judge. The commands its tools run are plain processes of
the container's user: they get no box, as an agent run's do (``panoengine.train.rl.box``),
so the container is all that holds them.

``--out`` (default ``./eval-out``) holds:

- ``plan.json``: the taskset module, the planned ``[task.key, task.hash]`` pairs in index
  order, the tries per task, the config, a digest of the taskset's code (the overlay's
  files, else the taskset module) and the Verifiers version. Written before the first
  request; a rerun whose plan differs is refused.
- ``attempts/NNN/``: one ``vf-run`` run directory per start, with its full traces.
- ``tries.jsonl``: one row per try, merged over the attempts (``core.try_row``).
- ``eval.json``: the header (``core.header``), written at the end of every start.

Rerunning the same command with the same ``--out`` continues: a task is done once it has
``--tries`` tries that did not error (an unscored try counts as an error); every other
task is run again, whole. Exit statuses: see ``panoengine/eval/__main__.py``.

Two commands for an RL taskset run in the same image: ``python -m panoengine.eval.validate``
checks its grader with no model (``validate.py``), and ``python -m panoengine.eval.filter``
keeps the tasks worth training on, with this runner (``filter.py``).
"""
