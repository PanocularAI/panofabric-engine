# Copyright (c) Panocular AI.
#
# The harness of a public Verifiers environment that exports none of its own
# (environment.py). Verifiers imports a harness by a plain module name, so this
# module is registered under one in each process that loads such an environment.

from panoengine.train.rl.harness import AgentHarness

__all__ = ["ChatHarness"]


class ChatHarness(AgentHarness):
    """One reply to the task's prompt, with no tools. Verifiers would otherwise give
    the model its bash harness: a shell."""

    async def run_agent(self, client, model, messages, data, trace) -> None:
        await client.chat.completions.create(model=model, messages=messages)
