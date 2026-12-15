# Copyright (c) Panocular AI.
"""An offline addition taskset for the eval runner's check, laid out as a code overlay.

Tasks ask "What is A + B?"; the stand-in endpoint (tests/eval_offline/stub_server.py)
answers wrong whenever A % 3 == 0. Three more tasks carry its fault markers: TRUNC (a
reply cut at its length limit), SLOW (past the try deadline) and FLAKY (HTTP 500 for the
first requests, then fine), and one prompt holds U+2028, U+2029 and U+0085. The runner
cannot pass taskset config, so all are on.
"""

import re

import verifiers.v1 as vf

from panoengine.train.rl.harness import AgentHarness


class AddData(vf.TaskData):
    answer: int


class AddTask(vf.Task[AddData]):
    data: AddData

    @vf.reward(weight=1.0)
    async def correct(self, trace: vf.Trace) -> float:
        numbers = re.findall(r"-?\d+", trace.last_reply or "")
        return 1.0 if numbers and int(numbers[-1]) == self.data.answer else 0.0


class AddTaskset(vf.Taskset[AddTask, vf.TasksetConfig]):
    def load(self) -> list[AddTask]:
        rows = [(f"add-{a}-{b}", "", a, b) for a, b in ((0, 10), (4, 11), (6, 12), (10, 13))]
        rows += [(f"fault-{m}", f"{m} ", 7, 8) for m in ("TRUNC", "SLOW", "FLAKY")]
        # Characters str.splitlines() splits on, copied into every line of the traces.
        rows += [("add-separators", "One\u2028two\u2029three\x85four. ", 2, 3)]
        return [
            AddTask(AddData(id=name, prompt=f"{marker}What is {a} + {b}? Reply with the number.",
                            answer=a + b), self.config.task)
            for name, marker, a, b in rows
        ]


class AddHarness(AgentHarness):
    async def run_agent(self, client, model, messages, data, trace) -> None:
        await client.chat.completions.create(model=model, messages=messages)


__all__ = ["AddTaskset", "AddHarness"]
