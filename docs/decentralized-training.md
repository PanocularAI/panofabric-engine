# What DiLoCo, HeLoCo and async actually do

[`docs/distributed.md`](distributed.md) covers *how to launch* decentralized training. This
page is about *which algorithm you are launching* and when each one is the right choice.

## The shared idea

All of these are answers to one problem: gradient synchronization assumes a fast, uniform
interconnect. Across datacenters — or across two HPC sites, or two boxes on home internet —
you have neither. Synchronizing every step would spend all its time waiting on the network.

So instead of exchanging **gradients every step**, islands train independently for `H` steps
and then exchange **pseudo-gradients**: the difference between where an island started the
window and where it ended up. One exchange per `H` steps instead of per step, which is
roughly an `H`-fold reduction in synchronization traffic.

An **island** here is one replica: a group of GPUs, possibly spanning several nodes, that
trains together with ordinary FSDP/TP inside. Islands talk to each other over the WAN via
Gloo on CPU; NCCL stays inside an island.

## Choosing one

| | What it does | Use it when |
|---|---|---|
| **solo** | No inter-island sync. Ordinary single-replica training. | One island. Baselines and debugging. |
| **DiLoCo** | All islands sync as a group at each window boundary, all-reduce style. | Islands are **similar in size and speed**. |
| **HeLoCo** | Islands push pseudo-gradients to a **parameter server** and pull back the global model, independently of one another. | Islands **differ** — 4×H100 alongside 8×A100 — or membership changes. |
| **async** | Like HeLoCo, but islands never block on a window boundary at all; the parameter server applies updates as they arrive. | Stragglers or unreliable links dominate, and you will trade some convergence quality for throughput. |

The practical dividing line is **DiLoCo vs HeLoCo**: DiLoCo is a collective, so the slowest
island sets the pace for everyone and every island must be present. HeLoCo replaces the
collective with a server, so a small island and a large one each proceed at their own rate.
That is what makes genuinely heterogeneous training work, and it is also why HeLoCo needs one
extra process (the parameter server) that DiLoCo does not.

## Fragments

A model can be split into **fragments** that sync on a staggered schedule instead of all at
once, so communication for one fragment overlaps computation on the next (the "streaming" in
Streaming DiLoCo). Two rules:

* `sync_steps` must be divisible by `num_fragments` — `tests/test_config_registry.py`
  enforces this for every preset.
* `num_fragments` must be **1** for a model whose spec has no `fragment_fn` (nothing can split
  it, so the whole model syncs as one unit). `hf_transformers` and `resnet` are in this case.

Fragments also cut the parameter server's peak memory, since it holds one fragment in flight
rather than a whole model.

## Choosing at launch, not in the recipe

The strategy is **not** a property of a recipe. Every recipe in `panoengine/train/` carries the
same default (see [`panoengine/train/strategies.py`](../panoengine/train/strategies.py)) and the
launcher overrides it:

```bash
uv run ./run_train.sh ... --fault_tolerance.semi_sync_method=heloco
```

This is why pretraining, LoRA fine-tuning and RL all get every strategy without any of them
implementing it: they are all `FaultTolerantTrainer.Config`, and the strategy is an argv value.

Useful knobs on the same config node:

| Flag | Meaning |
|---|---|
| `--fault_tolerance.sync_steps` | Window length `H`: local steps between exchanges. Larger = less traffic, more drift. |
| `--fault_tolerance.num_fragments` | How many pieces to stagger (see above). |
| `--fault_tolerance.fragment_sync_delay` | Inner steps to wait before blocking on a fragment's sync (the "tau" of the Streaming DiLoCo paper). Improves overlap, costs quality. |
| `--fault_tolerance.fragment_update_alpha` | Mixes local and global parameters after a sync. 0.0 = take the global parameters, keeping replicas identical. |
| `--fault_tolerance.rank0_synchronization_only` | Only rank 0 of a replica joins the exchange. Required for islands of differing size. |

One flow over a long link often carries only part of what the link can. Set
`PF_HUB_CONNECTIONS=K` in an island's environment to split each parameter-server push and pull,
and each relay fetch, over `K` connections. The bytes are the same; only the number of flows
changes. The default is 1 and the most is 32. A parameter-server transfer under 16 MiB stays on
one connection, since splitting it costs a round trip. An older parameter server that cannot
split transfers is used over one connection, with one warning in the log. The control plane
sets it per island from the measured link to the hub.

Decoupled RL sends each new policy to its generators through the relay. After the first
version, the trainer sends most versions as a patch on the one before: the positions whose
bf16 bits changed and their new values. Most of an RL step's update rounds away in the cast,
so a patch is a small part of the weights. A full copy still goes out at least every
`--full_copy_every` versions (default 10; 1 sends full copies only), with the patch
alongside, and whenever a patch would not be smaller. A generator that keeps up downloads
only patches. One that falls behind or starts late takes whichever costs less: the patches
since the version it holds, or the newest full copy and the patches after it. It checks
the result against a sha256 of the weights the trainer published. The trainer and each generator keep one more copy of
the weights in host memory for this. A generator or relay from before patches works on
full copies only, so such a generator sees a new version once per full copy.

Generators on many sites would each pull every version from the one relay on the hub, so its
uplink limits them all. A site can run a relay of its own instead. Set
`ASYNC_INFERENCE_SITE` to the same name on the site's generators, and
`ASYNC_INFERENCE_SITE_RELAY_HOST` to its own address on one of them: that one runs the site
relay on a free port and tells the hub relay where it is. The site relay pulls each shard from
the hub relay once, on the first request, in as many parallel ranges as `PF_HUB_CONNECTIONS`
gives, and streams it to every generator that asks while it still arrives. Generators ask it
for whole shards. Patches pass through it like full copies. Manifests still come from the hub
relay, so the site relay's bytes are checked against the hub's sha256 sums, and the site relay
checks each shard against them too before it keeps it. A generator whose site relay fails, is
gone, or serves bytes that do not check out takes the shards from the hub relay, and tries the
site relay again five minutes later. Set `ASYNC_INFERENCE_RELAY_TOKEN` to the same value on
the site's generators and on the hub relay: a site relay will not start without it and answers
only requests that carry it, and the hub relay takes a site relay's address only with it.

A site relay keeps its shards in RAM only while they fit four times over under the machine's
free memory and every memory limit on its own cgroup; when those limits can't be read it keeps
them on disk. A site whose generators share a filesystem has no need for one: they split each
version's shards through a cache there (`PF_ENV_CACHE_DIR`, or a Slurm job's shared home) and
take every shard over the link once already. So the control plane starts site relays only on
SSH pools with two or more of a run's generators, whose machines share no filesystem but reach
each other, and only where the hub runs off that pool.

## Where the implementations live

These algorithms are **not** in this repo. They subclass upstream internals, so they live in
the forks:

* [`torchft/heloco.py`](https://github.com/PanocularAI/torchft/blob/main/torchft/heloco.py),
  `async_diloco.py`, `semi_async_*` — plus the `manager.py` / `local_sgd.py` /
  `parameter_server.py` hooks they depend on.
* DiLoCo itself is upstream torchft, wired in through
  `torchtitan.experiments.torchft`.

What lives here is everything that only *composes* those public classes. See
[FORK-DELTA.md](../FORK-DELTA.md) for the full line.
