#!/usr/bin/env python
"""Runnable check for the tool-calling loss mask. No framework, just asserts.

    <engine-venv>/bin/python test_tool_chat.py

Verifies on the REAL Qwen3 chat template that every assistant span is trained,
that nothing else is, and that the packaged data all renders.
"""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "models"))

import grain.python as grain  # noqa: E402
import numpy as np  # noqa: E402
from torchtitan.components.data import DatasetBuildContext  # noqa: E402

from sft_tool_qwen.tool_chat import (  # noqa: E402
    IGNORE_INDEX,
    ToolChatProcessor,
    assistant_header_ids,
    conversation_processor,
    load_conversations,
    mask_labels,
)

DATA = HERE / "models" / "sft_tool_qwen" / "data.json"
REPO = "Qwen/Qwen3-4B"


def _tokenizer():
    """The real HFBackendTokenizer, loaded by path.

    Its package __init__ imports transformers, which a bare dev box often has
    pinned incompatibly; the module itself only needs torchtitan.
    """
    import torchtitan
    src = (Path(torchtitan.__file__).parent
           / "experiments/transformers_modeling_backend/tokenizer.py")
    spec = importlib.util.spec_from_file_location("_hf_backend_tokenizer", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    from huggingface_hub import snapshot_download
    path = snapshot_download(
        REPO, allow_patterns=["tokenizer*", "special_tokens_map.json", "config.json"]
    )
    return mod.HFBackendTokenizer(tokenizer_path=path)


def _spans(labels):
    """Token ids of each contiguous trained run."""
    out, cur = [], []
    for label in labels:
        if label != IGNORE_INDEX:
            cur.append(label)
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def check_folder() -> None:
    """A folder is read as its .json and .jsonl files, in name order. Needs no
    tokenizer: `python -c 'import test_tool_chat as t; t.check_folder()'`."""
    chat = {"messages": [{"role": "user", "content": "hi"},
                         {"role": "assistant", "content": "hello"}]}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "b.jsonl").write_text(json.dumps({**chat, "tools": []}) + "\n\n")
        (root / "a.json").write_text(json.dumps([chat, chat]))
        (root / "notes.txt").write_text("not data")
        (root / "sub").mkdir()
        (root / "sub" / "c.jsonl").write_text(json.dumps(chat) + "\n")
        rows = [conversation_processor(r) for r in load_conversations(str(root))]
        assert rows == [chat, chat, {**chat, "tools": []}], rows
        (root / "none").mkdir()
        try:
            load_conversations(str(root / "none"))
        except ValueError:
            pass
        else:
            raise AssertionError("a folder with no data file must raise")
    print("folder: OK")


def main() -> None:
    check_folder()
    tk = _tokenizer()
    header = assistant_header_ids(tk)
    assert header, "empty assistant header"
    print(f"assistant header ids: {header}  eot: {tk.eos_id}")

    # --- unit: the mask itself ------------------------------------------------
    # header=[9,9], eot=0.  tokens: A A H H x y 0 B H H z 0
    toks = [7, 7, 9, 9, 1, 2, 0, 8, 9, 9, 3, 0]
    labels = mask_labels(toks, [9, 9], 0)
    trained = {i + 1 for i, v in enumerate(labels) if v != IGNORE_INDEX}
    assert trained == {4, 5, 6, 10, 11}, trained          # spans incl. terminators
    assert all(labels[i - 1] == toks[i] for i in trained)  # labels are shifted by one
    try:
        mask_labels([1, 2, 3], [9, 9], 0)
    except ValueError:
        pass
    else:
        raise AssertionError("a sample with no assistant turn must raise")

    # --- end to end over the packaged data -----------------------------------
    process = ToolChatProcessor.Config(messages_fn=conversation_processor).build(
        context=DatasetBuildContext(
            tokenizer=tk,
            max_context_length=4096,
            num_tokens_per_microbatch=4 * 4096,
            read_options=grain.ReadOptions(),
        )
    )
    rows = list(load_conversations(str(DATA)))
    total_spans = total_trained = total_tokens = 0
    for i, row in enumerate(rows):
        result = process(row, np.random.default_rng(0))
        assert result is not None, f"row {i} was dropped -- raise max_context_length"
        inputs, labels = result.input_ids.tolist(), result.labels.tolist()
        assert len(inputs) == len(labels)

        payload = conversation_processor(row)
        expected = sum(1 for m in payload["messages"] if m["role"] == "assistant")
        spans = _spans(labels)
        assert len(spans) == expected, (
            f"row {i}: {len(spans)} trained spans, {expected} assistant turns"
        )

        for span in spans:
            assert span[-1] == tk.eos_id, f"row {i}: span does not end at end-of-turn"
            text = tk.decode(span, skip_special_tokens=False)
            # The environment's turns must never be a target.
            assert "tool_response" not in text, f"row {i}: tool result is trained"
            assert "<|im_start|>" not in text, f"row {i}: span crosses a turn header"

        calls = sum(len(m["tool_calls"]) for m in payload["messages"] if m.get("tool_calls"))
        trained_text = "".join(tk.decode(s, skip_special_tokens=False) for s in spans)
        assert trained_text.count("<tool_call>") == calls, (
            f"row {i}: expected {calls} <tool_call> blocks in the trained spans"
        )

        total_spans += len(spans)
        total_trained += sum(1 for v in labels if v != IGNORE_INDEX)
        total_tokens += len(labels)

    # The bug this pipeline exists to avoid: a dangling generation prompt at the
    # end of the rendered text, which the mask would train the model to emit.
    payload = conversation_processor(rows[0])
    text = tk.apply_chat_template(
        payload["messages"], tools=payload["tools"], add_generation_prompt=False
    )
    assert not text.rstrip("\n").endswith("assistant"), (
        "render ends with a dangling assistant header"
    )

    pct = 100 * total_trained / total_tokens
    print(f"{len(rows)} rows, {total_spans} assistant spans, "
          f"{total_trained}/{total_tokens} tokens trained ({pct:.1f}%)")
    print("OK")


if __name__ == "__main__":
    main()
