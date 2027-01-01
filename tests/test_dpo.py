"""Preference tuning (panoengine.train.dpo): the pair file's checks, the pair
microbatch, the reference's adapters-off pass, and DPO's loss against TRL's
formula."""

import contextlib
import json
import math
from types import SimpleNamespace

import grain.python as grain
import numpy as np
import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torchtitan.components.checkpointer.base import ModelWrapper
from torchtitan.components.data.types import DatasetBuildContext, DatasetIterationPolicy
from torchtitan.components.loss import IGNORE_INDEX

from panoengine.train import dpo

GOOD = {"prompt": "2+2?", "chosen": "4", "rejected": "5"}


def _file(tmp_path, *rows, name="pairs.jsonl"):
    path = tmp_path / name
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))
    return path


class CharTokenizer:
    """One token per character and a template that writes ``[role]content#`` per
    turn: enough of a chat tokenizer to see which tokens carry labels."""

    eos_id = ord("#")

    def apply_chat_template(self, messages, *, add_generation_prompt):
        text = "".join(f"[{m['role']}]{m['content']}#\n" for m in messages)
        return text + ("[assistant]" if add_generation_prompt else "")

    def encode(self, text, *, add_bos, add_eos):
        del add_eos
        return [0] * add_bos + [ord(c) for c in text]


def test_a_text_prompt_is_one_user_message(tmp_path):
    [pair] = dpo.read_pairs(_file(tmp_path, GOOD))
    assert pair.prompt == ({"role": "user", "content": "2+2?"},)
    assert (pair.chosen, pair.rejected) == ("4", "5")


def test_chat_prompts_keep_their_turns_and_blank_lines_are_skipped(tmp_path):
    chat = {
        **GOOD,
        "prompt": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "q"}],
        "id": 7,
    }
    pairs = dpo.read_pairs(_file(tmp_path, GOOD, "  ", chat))
    assert [p.where.rsplit(" ", 1)[1] for p in pairs] == ["1", "3"]
    assert pairs[1].prompt == tuple(chat["prompt"])


def test_a_folder_reads_its_jsonl_files_in_name_order(tmp_path):
    _file(tmp_path, {**GOOD, "chosen": "b"}, name="b.jsonl")
    _file(tmp_path, {**GOOD, "chosen": "a"}, name="a.jsonl")
    _file(tmp_path, "not a pair", name="notes.txt")
    assert [p.chosen for p in dpo.read_pairs(tmp_path)] == ["a", "b"]


@pytest.mark.parametrize(
    ("row", "why"),
    [
        ("{not json", "not JSON"),
        ("[1, 2]", "a pair is a JSON object"),
        ({"prompt": "x", "chosen": "a"}, "missing rejected"),
        ({**GOOD, "chosen": " "}, "chosen must be a non-empty string"),
        ({**GOOD, "rejected": 3}, "rejected must be a non-empty string"),
        ({**GOOD, "rejected": "4"}, "the same answer"),
        ({**GOOD, "prompt": []}, "prompt must be"),
        ({**GOOD, "prompt": [{"role": "user"}]}, "prompt must be"),
        (
            {**GOOD, "prompt": [
                {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}
            ]},
            "ends with an assistant message",
        ),
    ],
)
def test_a_bad_line_is_refused_with_its_line_number(tmp_path, row, why):
    with pytest.raises(dpo.PreferenceDataError, match=rf"pairs\.jsonl line 2: .*{why}"):
        dpo.read_pairs(_file(tmp_path, GOOD, row))


@pytest.mark.parametrize(
    ("make", "why"),
    [
        (lambda d: d / "none.jsonl", "cannot read preference file"),
        (lambda d: d, "holds no .jsonl file"),
        (lambda d: _file(d, ""), "holds no preference pairs"),
    ],
)
def test_a_missing_or_empty_source_is_refused(tmp_path, make, why):
    with pytest.raises(dpo.PreferenceDataError, match=why):
        dpo.read_pairs(make(tmp_path))


def test_labels_cover_the_answer_and_its_end_of_turn_only(tmp_path):
    [pair] = dpo.read_pairs(_file(tmp_path, GOOD))
    chosen, rejected = dpo.tokenize_pair(pair, CharTokenizer(), max_len=64)
    for seq, answer in ((chosen, "4#"), (rejected, "5#")):
        tokens = [*seq.input_ids, seq.labels[-1]]
        assert "".join(map(chr, tokens[1:])) == "[user]2+2?#\n[assistant]" + answer
        assert [chr(t) for t in seq.labels if t != IGNORE_INDEX] == list(answer)


def test_a_pair_longer_than_the_context_is_none(tmp_path):
    [pair] = dpo.read_pairs(_file(tmp_path, GOOD))
    assert dpo.tokenize_pair(pair, CharTokenizer(), max_len=20) is None


def test_a_template_that_rewrites_the_prompt_is_refused(tmp_path):
    class Rewrites(CharTokenizer):
        def apply_chat_template(self, messages, *, add_generation_prompt):
            text = super().apply_chat_template(
                messages, add_generation_prompt=add_generation_prompt
            )
            return text if add_generation_prompt else f"!{text}"

    [pair] = dpo.read_pairs(_file(tmp_path, GOOD))
    with pytest.raises(dpo.PreferenceDataError, match="line 1: the model's chat template"):
        dpo.tokenize_pair(pair, Rewrites(), max_len=64)


def _build(path, *, max_len=64, num_tokens=256, max_num_documents=None):
    context = DatasetBuildContext(
        tokenizer=CharTokenizer(),
        max_context_length=max_len,
        num_tokens_per_microbatch=num_tokens,
        read_options=grain.ReadOptions(),
        max_num_documents=max_num_documents,
    )
    policy = DatasetIterationPolicy(
        seed=0, shuffle=False, repeat=False, dp_rank=0, dp_world_size=1,
        streaming_shuffle_buffer_size=1,
    )
    source = dpo.PreferenceSource(path=str(path))
    return context, dpo.PreferenceDataset(source=source).build(
        context=context, dataset_iteration_policy=policy
    )


def test_pairs_that_do_not_fit_are_left_out_with_one_warning(tmp_path, caplog):
    long = {**GOOD, "prompt": "x" * 40}
    _, data = _build(_file(tmp_path, long, GOOD, long), max_len=30)
    assert len([row for row in data if row is not None]) == 1
    assert "2 of 3 preference pairs do not fit 30 tokens" in caplog.text
    assert "pairs.jsonl line 1" in caplog.text


def test_a_file_with_no_pair_that_fits_is_refused(tmp_path):
    with pytest.raises(dpo.PreferenceDataError, match="1 of 1 .* raise seq_len"):
        _build(_file(tmp_path, GOOD), max_len=10)


def test_a_preset_without_a_path_is_refused():
    with pytest.raises(dpo.PreferenceDataError, match="--dataset_path"):
        _build("")


def _microbatch(tmp_path):
    context, data = _build(_file(tmp_path, GOOD, {**GOOD, "chosen": "12", "rejected": "3"}))
    collator = dpo.PreferenceCollator(dpo.PreferenceCollator.Config(), context=context)
    assert collator.num_rows_per_microbatch() == 2  # 256 // (2 * 64)
    return collator(list(data))


def test_a_microbatch_holds_whole_pairs_each_answer_tagged(tmp_path):
    batch = _microbatch(tmp_path)
    seq = batch.model_kwargs["loss_kwargs"]["dpo_seq"]
    starts = (batch.positions == 0) & ~batch.padding_mask
    assert int(starts.sum()) == 4  # chosen and rejected of two pairs
    answers = [
        "".join(chr(t) for t in batch.labels[seq == k].tolist()) for k in range(4)
    ]
    assert answers == ["4#", "5#", "12#", "3#"]
    assert bool(((seq >= 0) == (batch.labels != IGNORE_INDEX)).all())
    assert int(batch.loss_token_counts) == 2  # normalized by pairs


@pytest.mark.parametrize(
    ("num_tokens", "cap", "why"),
    [(100, None, "cannot hold a preference pair"), (256, 3, "max_num_documents=3")],
)
def test_a_microbatch_too_small_for_its_pairs_is_refused(tmp_path, num_tokens, cap, why):
    context, _ = _build(_file(tmp_path, GOOD), num_tokens=num_tokens, max_num_documents=cap)
    with pytest.raises(ValueError, match=why):
        dpo.PreferenceCollator(dpo.PreferenceCollator.Config(), context=context)


def test_one_pair_by_hand():
    # pi - ref: chosen +0.5, rejected -0.5, so the margin is 1 and beta * margin 0.1.
    loss = dpo.DPOLoss(dpo.DPOLoss.Config(beta=0.1))
    losses, chosen, rejected, present = dpo.dpo_terms(
        torch.tensor([0.25, 0.25, -0.5, 0.0]),
        torch.zeros(4),
        torch.tensor([0, 0, 1, -1]),
        loss.beta,
    )
    assert losses[0].item() == pytest.approx(math.log1p(math.exp(-0.1)))
    assert (chosen[0].item(), rejected[0].item()) == pytest.approx((0.05, -0.05))
    assert present.tolist() == [True, False]


def _trl_dpo_loss(logits, labels, ref, seq, beta):
    """TRL's sigmoid DPO loss (DPOTrainer.dpo_loss, label_smoothing 0), each answer's
    log-probs summed from its own slice of the logits, averaged over pairs."""
    logps = torch.log_softmax(logits.float(), -1)
    sums = {}
    for k in seq.unique().tolist():
        if k < 0:
            continue
        idx = (seq == k).nonzero().squeeze(1)
        policy = logps[idx, labels[idx]].sum()
        sums[k] = (policy, ref[idx].sum())
    losses = []
    for i in range(len(sums) // 2):
        (pc, rc), (pr, rr) = sums[2 * i], sums[2 * i + 1]
        losses.append(-F.logsigmoid(beta * ((pc - pr) - (rc - rr))))
    return torch.stack(losses).mean()


def test_the_loss_and_its_gradient_match_trl(tmp_path):
    batch = _microbatch(tmp_path)
    seq = batch.model_kwargs["loss_kwargs"]["dpo_seq"]
    torch.manual_seed(0)
    logits = torch.randn(len(batch.labels), 128, dtype=torch.float64, requires_grad=True)
    ref = torch.randn(len(batch.labels), dtype=torch.float64)
    ours = dpo.DPOLoss(dpo.DPOLoss.Config(beta=0.3))
    loss, _ = ours(
        logits, batch.labels, batch.loss_token_counts, dpo_seq=seq, ref_logprobs=ref
    )
    (ours_grad,) = torch.autograd.grad(loss, logits)
    expected = _trl_dpo_loss(logits, batch.labels, ref, seq, beta=0.3)
    (trl_grad,) = torch.autograd.grad(expected, logits)
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)
    torch.testing.assert_close(ours_grad, trl_grad, atol=1e-6, rtol=1e-5)


def test_the_metrics_average_every_pair_since_the_last_log():
    loss = dpo.DPOLoss(dpo.DPOLoss.Config(beta=1.0))
    seq = torch.tensor([0, 1, 2, 3])
    loss(torch.zeros(4, 2), torch.zeros(4, dtype=torch.long), None, dpo_seq=seq,
         ref_logprobs=torch.tensor([0.0, 0.0, 0.0, 0.0]))
    # log-probs of label 0 under zero logits are -log 2 each, ref 0: margins 0.
    loss(torch.tensor([[2.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 2.0]]),
         torch.zeros(4, dtype=torch.long), None, dpo_seq=seq, ref_logprobs=torch.zeros(4))
    metrics = {k: v.item() for k, v in loss.window_metrics(None).items()}
    up, down = -math.log1p(math.exp(-2.0)), -math.log1p(math.exp(2.0))
    half = -math.log(2.0)
    assert metrics["dpo/accuracy"] == pytest.approx(0.5)  # the first two margins are 0
    assert metrics["dpo/chosen_reward"] == pytest.approx((2 * half + up + half) / 4)
    assert metrics["dpo/rejected_reward"] == pytest.approx((2 * half + half + down) / 4)
    assert metrics["dpo/reward_margin"] == pytest.approx((up - half + half - down) / 4)
    assert loss.window_metrics(None) == {}


def test_beta_must_be_positive():
    with pytest.raises(ValueError, match="loss.beta must be above 0"):
        dpo.DPOLoss(dpo.DPOLoss.Config(beta=0.0))


def test_adapters_off_leaves_the_base_projection():
    from torchtitan.models.common.linear import Linear
    from torchtitan.models.common.lora import get_lora_linear

    layer = get_lora_linear(Linear).Config(in_features=4, out_features=3, rank=2, alpha=4.0).build()
    layer.init_states()
    torch.nn.init.ones_(layer.lora_b.weight)
    x = torch.randn(5, 4)
    with dpo._adapters_off([layer]):
        torch.testing.assert_close(layer(x), x @ layer.weight.T)
    assert not torch.allclose(layer(x), x @ layer.weight.T)  # back on after


class WithDropout(torch.nn.Module):
    """A tiny Hugging Face model with dropout, as the trainer builds and calls it."""

    def __init__(self, config):
        super().__init__()
        from transformers import AutoModelForCausalLM

        self.config = config
        with torch.device("cpu"):  # the reference is built on the meta device
            self.hf = AutoModelForCausalLM.from_config(config)

    def forward(self, inputs, **kwargs):
        return self.hf(input_ids=inputs[None]).logits[0]

    def preprocess_inputs(self, batch, **kwargs):
        return batch["input"], batch["labels"], {}, None

    def parallelize(self, **kwargs):
        return self

    def to_empty(self, **kwargs):  # its weights come from the starting checkpoint
        return self

    def init_weights(self, **kwargs):
        pass


def _trainer(policy, start):
    """What Preferences reads of a trainer, the starting checkpoint at ``start``."""
    dcp.save(ModelWrapper(policy).state_dict(), checkpoint_id=str(start))
    engine = SimpleNamespace(
        model_parts=[policy],
        loss_fn=dpo.DPOLoss(dpo.DPOLoss.Config()),
        parallelism_context=SimpleNamespace(
            activate_spmd=contextlib.nullcontext, dp_enabled=False
        ),
        precision=SimpleNamespace(dtype="float32"),
        model_config=SimpleNamespace(build=lambda: WithDropout(policy.config)),
        config=SimpleNamespace(parallelism=None),
        output_dir=str(start),
        _parallelize_kwargs=dict,
        device=torch.device("cpu"),
        state_dict_adapter=SimpleNamespace(
            to_hf=dict, from_hf=dict, get_hf_storage_reader=dcp.FileSystemReader
        ),
        max_num_documents=None,
        preprocess_inputs_kwargs={},
    )
    return SimpleNamespace(
        engine=engine,
        config=SimpleNamespace(hf_assets_path=str(start)),
        metrics_processor=SimpleNamespace(log_async=lambda *a, **k: None),
    )


def _with_dropout(kind):
    from transformers import GPT2Config, Qwen3Config

    if kind == "gpt2":  # dropout modules
        return GPT2Config(
            vocab_size=128, n_positions=256, n_embd=16, n_layer=1, n_head=2,
            resid_pdrop=0.5, embd_pdrop=0.5, attn_pdrop=0.5, tie_word_embeddings=False,
        )
    return Qwen3Config(  # a rate the attention applies in training mode
        vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8, attention_dropout=0.5,
    )


@pytest.mark.parametrize("kind", ["gpt2", "qwen3"])
def test_a_model_with_dropout_starts_at_log_2(tmp_path, kind):
    """The reference scores in eval mode and the tuned model trains without dropout, so
    the two agree before the first update."""
    torch.manual_seed(0)
    batch = _microbatch(tmp_path)
    policy = WithDropout(_with_dropout(kind)).train()
    assert not torch.equal(policy(batch.input), policy(batch.input))  # dropout is on
    trainer = _trainer(policy, tmp_path / "start")
    [batch] = dpo.Preferences(trainer).with_reference([batch])
    loss, _ = trainer.engine.loss_fn(
        policy(batch.input), batch.labels, batch.loss_token_counts,
        **batch.model_kwargs["loss_kwargs"],
    )
    assert loss.item() == pytest.approx(math.log(2), abs=1e-6)


def test_dpo_presets_read_pairs_from_the_dataset_path():
    from panoengine.train.cli import EngineConfigLoader
    from panoengine.train.config import apply_cli_knobs

    cfg = apply_cli_knobs(
        EngineConfigLoader().load(
            ["--module", "models.lora", "--config", "lora_dpo_qwen3_0_6b",
             "--dataset_path=/data/pairs.jsonl", "--loss.beta=0.2"]
        )
    )
    assert cfg.dataloader.dataset.source.path == "/data/pairs.jsonl"
    assert cfg.loss.beta == 0.2
    dpo.check_config(cfg)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda c: setattr(c, "dataset", "c4"), "--dataset and --token_dataset"),
        (lambda c: setattr(c.parallelism, "pipeline_parallel_degree", 2), "pipeline and context"),
        (lambda c: setattr(c.parallelism, "context_parallel_degree", 2), "pipeline and context"),
        (lambda c: setattr(c.training, "disable_accelerator_graphs", False), "accelerator_graphs"),
        (lambda c: setattr(c, "held_out_every", 20), "drop --held_out_every"),
    ],
)
def test_what_a_preference_run_cannot_do_is_refused(change, why):
    from models.lora.config_registry import lora_dpo_qwen3_0_6b

    cfg = lora_dpo_qwen3_0_6b()
    change(cfg)
    with pytest.raises(ValueError, match=why):
        dpo.check_config(cfg)


def test_a_dpo_microbatch_fits_one_pair_at_least():
    from models.lora.config_registry import lora_dpo_qwen3_8b

    cfg = lora_dpo_qwen3_8b()  # the LoRA preset's microbatch is one sequence
    assert cfg.training.num_tokens_per_microbatch_per_dp_rank == 2 * cfg.model.max_context_length
    assert np.isclose(cfg.optim.optimizer.optimizers[0].lr, 5e-6)
