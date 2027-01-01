"""The engine-owned CLI knobs (panoengine.train.config) through the engine's
loader, i.e. exactly the argv the control plane builds."""
from types import SimpleNamespace

import pytest

from panoengine.train.cli import EngineConfigLoader
from panoengine.train.config import apply_cli_knobs, tokens_per_step

BASE = ["--module", "models.llama3", "--config", "llama3_debugmodel"]


def _parse(*flags):
    return apply_cli_knobs(EngineConfigLoader().load([*BASE, *flags]))


def test_defaults_leave_the_preset_alone_and_checkpointing_off():
    cfg = _parse()
    assert cfg.checkpointer is None
    single = cfg.dataloader.dataset.dataset
    assert single.source.load_dataset_kwargs["data_files"] == "tests/assets/c4_test/data.json"


def test_every_knob_lands_in_the_upstream_field():
    cfg = _parse(
        "--dataset=c4", "--dataset_path=/data/c4", "--lr=1e-5",
        "--enable_checkpoint", "--checkpointer.folder=checkpoint/run/replica-0",
    )
    source = cfg.dataloader.dataset.dataset.source
    assert source.path == "/data/c4" and source.name == "en"  # c4's own config kept
    assert "data_files" not in source.load_dataset_kwargs
    assert [o.lr for o in cfg.optim.optimizer.optimizers] == [1e-5]
    assert cfg.checkpointer.folder == "checkpoint/run/replica-0"


def test_a_path_alone_replaces_data_files():
    source = _parse("--dataset_path=./assets/c4_test").dataloader.dataset.dataset.source
    assert source.path == "./assets/c4_test" and source.load_dataset_kwargs == {}


def test_unknown_dataset_is_refused():
    with pytest.raises(ValueError, match="known datasets"):
        _parse("--dataset=c5")


def test_lora_refuses_targets_that_match_nothing():
    from models.lora.config_registry import apply_lora, lora_qwen3_0_6b

    cfg = lora_qwen3_0_6b()
    cfg.lora_target_modules = "wq,wo"
    with pytest.raises(ValueError, match=r"renamed upstream: \{'wq': 'wqkv'\}"):
        apply_lora(cfg)


def _training(*flags, module="models.llama3", config="llama3_debugmodel"):
    return EngineConfigLoader().load(["--module", module, "--config", config, *flags])


def test_batch_shape_knobs_are_sequences_of_seq_len_tokens():
    # llama3_debugmodel: 8 sequences x 2048 tokens.
    cfg = apply_cli_knobs(_training("--local_batch_size=2", "--global_batch_size=16",
                                    "--seq_len=4096"))
    t = cfg.training
    assert t.num_tokens_per_microbatch_per_dp_rank == 2 * 4096
    assert t.num_tokens_per_train_step == 16 * 4096
    assert cfg.model.max_context_length == 4096


def test_document_capacity_follows_the_final_batch():
    """Accelerator graphs need dataloader.max_num_documents; it is sized from
    the token budget the batch knobs leave, by upstream's estimate."""
    assert _parse().dataloader.max_num_documents == 32  # 8 x 2048 tokens
    cfg = apply_cli_knobs(_training("--local_batch_size=2", "--seq_len=1024"))
    assert cfg.dataloader.max_num_documents == 16  # the floor
    cfg = apply_cli_knobs(_training("--dataloader.max_num_documents=5"))
    assert cfg.dataloader.max_num_documents == 5  # an explicit value stands


def test_seq_len_alone_keeps_the_presets_batch_in_sequences():
    t = apply_cli_knobs(_training("--seq_len=4096")).training
    assert t.num_tokens_per_microbatch_per_dp_rank == 8 * 4096  # was 8 x 2048


def test_a_longer_seq_len_grows_the_models_rope_cache():
    from torchtitan.models.base.module import Module

    cfg = apply_cli_knobs(_training("--seq_len=8192"))
    lengths = {c.max_context_length for _, c, *_ in cfg.model.traverse(Module.Config, recurse=True)
               if hasattr(c, "max_context_length")}
    assert lengths == {8192} and cfg.model.max_context_length == 8192


def test_resnet_counts_images_not_image_side_tokens():
    t = apply_cli_knobs(_training("--local_batch_size=32", module="models.resnet",
                                  config="resnet18_cifar10")).training
    assert t.num_tokens_per_microbatch_per_dp_rank == 32


def test_rl_lr_reaches_every_trainer_optimizer():
    pytest.importorskip("vllm")
    from panoengine.train.rl.controller import apply_lr

    cfg = EngineConfigLoader().load(["--module", "panoengine.train.rl.config_registry",
                                     "--config", "rl_heloco_qwen3_0_6b", "--lr=5e-6"])
    apply_lr(cfg)
    assert [o.lr for o in cfg.trainer.optim.optimizer.optimizers] == [5e-6]


def test_a_token_dataset_replaces_the_presets_dataloader():
    from torchtitan.components.data.token_files import TokenFileDataLoader

    cfg = _parse("--token_dataset=pf-datasets/ab/files", "--token_data_step_samples=24",
                 "--token_data_offset=8", "--token_data_island_samples=8")
    dl = cfg.dataloader
    assert isinstance(dl, TokenFileDataLoader.Config)
    assert (dl.path, dl.step_samples, dl.offset, dl.island_samples) == (
        "pf-datasets/ab/files", 24, 8, 8)
    assert (dl.max_num_documents, dl.seed, dl.shuffle) == (32, 42, True)  # the preset's
    cfg = apply_cli_knobs(_training("--token_dataset=d", "--local_batch_size=2",
                                    "--seq_len=1024"))
    assert cfg.dataloader.max_num_documents == 16  # follows the batch, as for raw text


def test_a_token_dataset_with_another_dataset_is_refused():
    with pytest.raises(ValueError, match="drop --dataset"):
        _parse("--token_dataset=d", "--dataset_path=./assets/c4_test")


def test_a_token_dataset_refuses_a_preset_that_masks_chat_turns():
    import dataclasses

    from torchtitan.components.data.text_datasets import ChatProcessor

    cfg = _training("--token_dataset=d")
    packing = cfg.dataloader.dataset
    chat = dataclasses.replace(packing.dataset, processor=ChatProcessor.Config(messages_fn=list))
    cfg = dataclasses.replace(cfg, dataloader=dataclasses.replace(
        cfg.dataloader, dataset=dataclasses.replace(packing, dataset=chat)))
    with pytest.raises(ValueError, match="reads its data with ChatProcessor.Config"):
        apply_cli_knobs(cfg)


def test_a_token_dataset_refuses_a_document_cap_below_a_microbatch_s_samples():
    import dataclasses

    cfg = _training("--token_dataset=d", "--local_batch_size=4")
    cfg = dataclasses.replace(cfg, dataloader=dataclasses.replace(
        cfg.dataloader, max_num_documents=3))
    with pytest.raises(ValueError, match="max_num_documents=3 is below the 4 samples"):
        apply_cli_knobs(cfg)


@pytest.mark.parametrize("heal_by", [1, 5])
def test_an_island_that_skipped_the_save_stops_unless_its_first_quorum_healed(
    monkeypatch, heal_by
):
    """PF_CKPT_PEER: by sync_steps steps in, past its first quorum, a peer must have
    healed it, so it took the peer's step. Still
    counting only its own steps it would train from scratch: it stops, and its relaunch
    downloads the save. Not checked before that step, nor after it."""
    from types import SimpleNamespace

    from panoengine.train import config, resume

    def one_step(trainer, _it):
        trainer.engine.num_completed_steps += 1

    monkeypatch.setattr(config.FaultTolerantTrainer, "train_step", one_step)

    def island(start: int):
        trainer = object.__new__(config.EngineTrainer)
        trainer.dataloader = object()
        trainer.engine = SimpleNamespace(num_completed_steps=start)
        trainer._first_sync, trainer._peer_heals, trainer._steps_run = heal_by, True, 0
        return trainer

    alone = island(0)
    for _ in range(heal_by - 1):
        config.EngineTrainer.train_step(alone, iter(()))  # before its first quorum
    with pytest.raises(resume.ResumeError, match="no peer healed it"):
        config.EngineTrainer.train_step(alone, iter(()))

    healed = island(0)
    for _ in range(heal_by - 1):
        config.EngineTrainer.train_step(healed, iter(()))
    healed.engine.num_completed_steps = 289  # the quorum's heal loads the peer's step
    config.EngineTrainer.train_step(healed, iter(()))
    healed.engine.num_completed_steps = 0
    config.EngineTrainer.train_step(healed, iter(()))  # checked once only

    on_disk = island(40)  # its own disk held a save
    for _ in range(heal_by):
        config.EngineTrainer.train_step(on_disk, iter(()))


def test_token_data_is_placed_at_the_step_with_the_islands_own_dp():
    from types import SimpleNamespace

    from torchtitan.components.data.token_files import TokenFileDataLoader

    from panoengine.train.config import _place_token_data

    class Loader(TokenFileDataLoader):
        def __init__(self):
            self.seeks = []

        def seek(self, step, **kw):
            self.seeks.append((step, kw))

    mesh = SimpleNamespace(get_local_rank=lambda: 1, size=lambda: 4)
    context = SimpleNamespace(dp_enabled=True, get_mesh=lambda name: mesh)
    trainer = SimpleNamespace(
        dataloader=Loader(), gradient_accumulation_steps=3, num_pp_microbatches=2,
        engine=SimpleNamespace(parallelism_context=context, num_completed_steps=41),
    )
    _place_token_data(trainer)
    assert trainer.dataloader.seeks == [
        (41, {"microbatches_per_step": 6, "dp_rank": 1, "dp_size": 4})
    ]
    trainer.dataloader = object()  # a raw-text loader keeps its own cursor
    _place_token_data(trainer)


def _held_out(*flags):
    cfg = _parse("--held_out_every=20", *flags)
    return cfg.dataloader.dataset.dataset, cfg.validator


def test_held_out_is_off_by_default():
    assert _parse().validator is None


def test_held_out_cuts_the_last_twentieth_of_a_local_dataset_from_training():
    from panoengine.train.held_out import HeldOutValidator

    train, validator = _held_out()
    assert isinstance(validator, HeldOutValidator.Config) and validator.freq == 20
    assert train.source.split == "train[:95%]"
    held = validator.dataloader.dataset.dataset.source
    assert held.split == "train[95%:]" and held.load_dataset_kwargs == train.source.load_dataset_kwargs


def test_held_out_reads_a_built_in_datasets_validation_split():
    from torchtitan.components.data.text_datasets import DATASETS

    train, validator = _held_out("--dataset=c4")
    assert train is DATASETS["c4"]  # training keeps all of it
    assert validator.dataloader.dataset.dataset is DATASETS["c4_validation"]


@pytest.mark.parametrize("flag, field, value", [
    ("--held_out_dataset=c4_validation", "path", "allenai/c4"),
    ("--held_out_dataset_path=/data/val", "path", "/data/val"),
])
def test_a_named_held_out_set_leaves_training_whole(flag, field, value):
    train, validator = _held_out(flag)
    assert train.source.split == "train"
    assert getattr(validator.dataloader.dataset.dataset.source, field) == value


@pytest.mark.parametrize("flags, semi_sync", [
    (["--fault_tolerance.enable", "--fault_tolerance.semi_sync_method=heloco"], "heloco"),
    (["--fault_tolerance.no_enable"], None),  # nothing synchronizes: its one model
])
def test_the_validator_knows_whose_global_model_it_scores(flags, semi_sync):
    assert _held_out(*flags)[1].semi_sync == semi_sync


@pytest.mark.parametrize("flags", [[], ["--dataset=c4"]])
def test_a_real_preset_scores_the_validation_split_of_its_local_copy(flags):
    """qwen3 streams c4: a local copy of it in its place keeps its validation split
    beside the training one, and training keeps all of its own."""
    cfg = apply_cli_knobs(_training(
        "--dataset_path=/data/c4", "--held_out_every=20", *flags,
        module="models.qwen3", config="qwen3_0_6b",
    ))
    train = cfg.dataloader.dataset.dataset.source
    held = cfg.validator.dataloader.dataset.dataset.source
    assert (train.path, train.name, train.split) == ("/data/c4", "en", "train")
    assert (held.path, held.name, held.split) == ("/data/c4", "en", "validation")


def test_a_streamed_dataset_without_a_validation_split_needs_a_named_held_out_set():
    with pytest.raises(ValueError, match="not read by index to hold its last part out of"):
        apply_cli_knobs(_training(
            "--dataset=c4_validation", "--held_out_every=20",
            module="models.qwen3", config="qwen3_0_6b",
        ))


@pytest.mark.parametrize("flags", [
    ["--dataset=c4", "--held_out_dataset=c4"],
    ["--dataset_path=/data/mine", "--held_out_dataset_path=/data/mine"],
    ["--held_out_dataset=c4_test"],  # the debug preset trains on it
])
def test_a_held_out_set_that_is_the_training_set_is_refused(flags):
    with pytest.raises(ValueError, match="the held-out set is the training set"):
        _parse("--held_out_every=20", *flags)


def test_held_out_follows_the_final_document_capacity():
    cfg = apply_cli_knobs(_training("--held_out_every=5", "--local_batch_size=2", "--seq_len=1024"))
    assert cfg.validator.dataloader.max_num_documents == cfg.dataloader.max_num_documents == 16


@pytest.mark.parametrize("flags, match", [
    (["--token_dataset=d"], "--token_dataset has no held-out split"),
    (["--fault_tolerance.enable", "--fault_tolerance.semi_sync_method=local_sgd",
      "--fault_tolerance.sync_steps=8"], "multiple of --fault_tolerance.sync_steps=8"),
])
def test_held_out_refuses_what_it_cannot_score_honestly(flags, match):
    with pytest.raises(ValueError, match=match):
        _parse("--held_out_every=20", *flags)


def test_token_files_take_a_named_held_out_set_from_the_presets_dataloader():
    cfg = _parse("--token_dataset=d", "--held_out_every=20", "--held_out_dataset_path=/data/val")
    assert cfg.validator.dataloader.dataset.dataset.source.path == "/data/val"


def test_a_lora_run_scores_its_datasets_validation_split():
    from torchtitan.components.data.text_datasets import DATASETS

    from models.lora.config_registry import lora_qwen3_0_6b

    cfg = lora_qwen3_0_6b()
    cfg.held_out_every = 20
    validator = apply_cli_knobs(cfg).validator
    assert validator.dataloader.dataset.dataset is DATASETS["c4_validation"]
@pytest.mark.parametrize("dp_enabled,expected", [(False, 2 * 4096), (True, 2 * 4096 * 4)])
def test_tokens_per_step_counts_this_islands_ranks(dp_enabled, expected):
    """Accumulation x microbatch tokens x this island's DP ranks, not every island's."""
    mesh = SimpleNamespace(size=lambda: 4)
    trainer = SimpleNamespace(
        engine=SimpleNamespace(parallelism_context=SimpleNamespace(
            dp_enabled=dp_enabled, get_mesh=lambda name: mesh)),
        gradient_accumulation_steps=2,
        num_pp_microbatches=1,
        config=SimpleNamespace(training=SimpleNamespace(
            num_tokens_per_microbatch_per_dp_rank=4096)),
    )
    assert tokens_per_step(trainer) == expected
