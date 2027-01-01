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

### Many small fragments with HeLoCo

With HeLoCo, an island splits the model into `num_fragments` (P) contiguous pieces of about
equal size, in parameter order (so a piece is a group of layers). It sends one piece every
`sync_steps / P` steps, in turn, and trains on while the exchange runs. The bytes per window
stay the same; each send is P times smaller, so the stream on the link is steadier.

An island takes a piece back `d` steps after it sent it. By default `d = sync_steps / P`,
the next send. Set `PF_FRAGMENT_SYNC_DELAY=d` in the island's environment (or
`fragment_sync_delay=d` on `AsyncDiLoCo`) to take it back sooner, from 1 to `sync_steps / P`.
Here 0 means the default, the whole gap to the next send. DiLoCo's
`--fault_tolerance.fragment_sync_delay=0` is the opposite: it waits at once.

What the island trains on a piece while it is away is carried over when the piece comes back:
`p = merged + (p_now - p_send)`. That goes with the piece's next push, so every step still
lands once, across restarts, token weights and sparse pushes. A smaller `d` only gives the
link less time. A probe that counts what reaches the server: P=2 kept 0.51 of its training
when the take overwrote the piece, 0.99 now; P=8 kept 0.86, now 0.98 (the rest is the last
pieces of a run, never sent). If the server's window advice (DyLU) makes `sync_steps / P`
shorter than `d`, a piece comes back at the next send, and the island says so once.

The link one island needs to the parameter server, for a model of N values:

    link = 8 * N * (up + 2) / P / (d * step time)   bits per second: no sync makes it wait

`up` is 2 bytes a value (bf16 pushes) or 1 (int8, `should_quantize`); the pull is bf16. At the
default `d` this is the run's mean rate whatever P: more pieces make each send smaller, not
the total. With P=1 every sync stops training. A whole-model sync pulls int8 differences
instead, so at

    link = 8 * N * (up + 1) / step time   bits per second

each sync stops the island for one step. Both are per island: the server's own link carries
every island's. A server `grace_period` of `d` steps or more can make islands wait at every
take, whatever their link. Each exchange's `comm/*` metrics carry the inner steps the island
had trained when it ended (0 for the first pull).

Measured on CPU: two islands, HeLoCo, a 3.3M-value byte-level model, `sync_steps=48`, 1,200
steps, bf16 wire, over loopback. The busiest second is the most bytes in any one second,
each send spread over its own transfer time.

| P | Bytes per send | Bytes per island | Busiest second, one island | Both islands |
|---|---|---|---|---|
| 1 | 10.2 MB | 256 MB | 13.3 MB | 23.3 MB |
| 2 | 6.65 MB | 332 MB | 6.71 MB | 13.4 MB |
| 8 | 1.66 MB | 332 MB | 3.95 MB | 7.90 MB |

Going from 2 to 8 pieces made each send 4 times smaller and the busiest second 41% lighter,
at the same total. Over loopback a send takes well under a second, so this measures the size
of a burst, not what a slow link needs: the formula above says that.

Held-out loss at equal steps, when the take overwrote what the island trained while a piece
was away, and now that it carries it over:

| P | Seed | Overwritten | Carried over |
|---|---|---|---|
| 2 | 1 | 2.15 | 2.05 |
| 2 | 2 | 2.08 | 1.96 |
| 8 | 1 | 1.98 | 1.91 |
| 8 | 2 | 1.95 | 1.98 |
| 8 | 3 | 1.93 | 1.94 |

Carrying over gained about 0.1 at P=2, where overwriting dropped half of each piece's
training. At P=8 the two are level on average (1.94 against 1.95), inside the 0.04 that one
setting moves between repeats, since asynchronous timing changes the order of merges. P=1
scored 1.95 in one run. A short CPU run over loopback says nothing about a slow link, GPU islands or
long training.

## When the parameter server restarts

A push whose reply never arrives is sent again under the same push id, and the server applies
each id once, so a dropped connection costs no window and applies none twice. While the
server is down, islands train on and keep the failed push to send again.

Started with `--checkpoint_path`, the server saves every `--checkpoint_every` revisions and
tells the islands, in each reply, which revision its last finished save holds. Each island
keeps its own pushes that no finished save holds yet. Started again on the same path, the
server resumes from its last save and refuses each island's next push once, saying which
revision it restored. The island then sends its own pushes after that revision, and the
refused one, again as one push. Its other fragments' lost pushes go with their next push.

What holds:

- Every window an island pushed is applied exactly once, across any number of restarts, as
  long as the island's process lives. An island that joined after the last save is covered.
- With fragments, a fragment's lost pushes wait for its next push, which may not come before
  the island stops. On a clean stop the island makes one short try to send what it still
  owes (and a push whose reply never came). What does not get through is named in a warning
  and lost.
- This is for pretraining islands. An RL trainer does not train on through a long outage: it
  stops once its pushes keep failing, so a server restart does not save its run.
- An island restarted under a new id has lost that memory: its windows since the server's
  last save are lost. None is applied twice.
- A server restored from an older copy than its last local save (say, from the bucket after
  its disk was lost) loses the windows in between. None is applied twice.
- With the default bf16 wire, a window sent again is rounded once more on the way.
- The memory this costs an island: its unsaved pushes, summed in float32. Normally up to two
  copies of the model, only when the server saves. A save that fails adds one copy until a
  later save succeeds; after two failed saves in a row the island stops with a plain error
  instead of growing further, since a restart would then cost those windows.

Without `--checkpoint_path`, a restarted server starts again from its initial model; each
island sends only the push the restart refused, and the rest of its progress is lost.

## When islands differ, lag or drop out

Three things keep the islands that are training from waiting on the others.

**Each push counts by the tokens behind it.** This is on by default. Each push says how
many tokens its island trains per step; the server keeps each island's latest count and
replies with their mean, and the island scales its next push by its tokens per step over that
mean. An island with half the batch of another counts half. Islands with the same batch
weigh exactly 1, so their runs are unchanged, bit for bit; runs whose islands have different
batch sizes change. The weight is per step, not per window, because a push already grows
with the steps behind it: weighting it by its window's tokens too would make an island with
twice the steps (DyLU) count four times as much. An island's first push weighs 1, since the
mean does not hold its count yet. The island applies the weight itself, so a push it sends
again after a server restart keeps its weight and is never weighted twice. The engine's
trainer sets `PF_TOKENS_PER_STEP` from its batch shape. To turn weighting off, set
`PF_TOKENS_PER_STEP=0` in every island's environment; an older server also gives no weights.
With HeLoCo, the block correction does not scale with the push: its confidence
`|D|/(|D| + kappa*|m|)` falls as a push gets smaller, so a push weighted down is shrunk and
rotated a little less than it would be at weight 1.

**The grace window adapts, per fragment.** `--grace_period=G` on the parameter server applies
pushes of one fragment that arrive close together as one batch, so each island gets the model
with all of them. The batch ends as soon as every island still in the run has pushed that
fragment. Otherwise it waits until the last island due is expected, from that island's own
gap between its pushes of the fragment, plus `G/10`, and never longer than `G`. It never waits
for an island that left (no heartbeat, or finished), and one that leaves mid-wait ends the
batch at once. An island that has not pushed a fragment twice yet gets the whole `G`, as does
every batch while the server knows no island by name (older engines). With fragments the wait
runs behind training, so it costs the islands nothing as long as it fits in a fragment's
window.

**Training goes on with fewer islands, for a set time.** `min_replicas` (the trainer's
`--fault_tolerance.min_replica_size`) is checked at startup and at every window boundary. By
default a boundary that finds fewer islands pauses training and waits; after
`min_replicas_timeout` (600 s) the island stops. With `PF_TRAIN_BELOW_MIN_S=T` in an island's
environment, the islands that are left train on for `T` seconds instead, then stop with the
reason. An island that comes back in that time rejoins as usual and the count ends. The
control plane sets it from the run's spec, and ends the run with that reason when an island
stops this way, instead of starting the island again. Startup still waits for the whole
cohort.

Measured on one CPU machine with real processes (three islands with `min_replicas=3`, one at
half speed, one stopped with `kill -9` mid-run, `T` and the timeout both 20 s): before, the
two islands left trained at most one more window, then sat 20.0 s at a boundary and stopped.
Now they sat 0 s, trained 23 and 11 more windows, and stopped 20.2 to 20.4 s after they saw
the cohort short. With the stopped island started again 8 s later, they never stopped. With
`G=1` s and whole-model sync, the fixed window held the fast island 1.0 s at each boundary
of a 2 s window; the adaptive one held it 0.5 s, and after the stop a push waited 0.02 s
instead of 1.0 s. With two fragments the boundaries held 0.003 s and a batch averaged 2.2
pushes.

## Smaller pushes

`PF_SPARSE_PUSH=F` in every island's environment makes each push send only about the fraction
`F` of each tensor's values: the ones largest in magnitude, as int8 with their positions, 5
bytes a value. The island keeps what a push leaves out, and what int8 rounds off, and adds it
to that fragment's next push, so nothing is lost but what is still kept when training ends. A
push at `F=0.01` is about a twentieth of an int8 one. `F` must be below 0.2, since from there
up a push is no smaller than an int8 one; the island refuses to start otherwise. It also
refuses a model with a tensor of more than 2**31 values, whose positions do not fit in 32
bits. It is off by default, and pulls are unchanged.

- What a push sent is what counts everywhere else: the server applies it exactly, a push sent
  again after a lost reply is the same bytes, and after a server restart an island sends again
  exactly what it had sent. What it kept stays with it through all of that and counts once.
- The token weight applies to a window before any of it is kept, so nothing is weighted twice.
- On a clean stop, what an island still owes after a server restart goes whole, with what
  that fragment had kept. Anything else it kept is dropped when it stops.
- It costs the island lead one more float32 copy of the model in memory, and CPU time to pick
  the largest values: 0.8 s for a whole push of a Qwen3-0.6B-sized model on 8 CPU threads,
  about what int8 takes. Each tensor's threshold comes from a sample of 65,536 of its values,
  so a push sends about the fraction, not exactly it. With fragments this runs behind training.
- An older parameter server takes no sparse pushes: the island sends it whole ones, carrying
  what it kept, and says so in its log at startup. The server needs no setting.
- The `comm/bytes_up` metric counts what each push put on the wire.

With HeLoCo, block correction compares a sparse push with the outer momentum only where the
push sent values. Compared with the whole momentum, a push that sends 1% of a tensor is
nearly orthogonal to it even where the two agree, so almost every block was bent toward the
momentum, and about half of each push was lost. Whole pushes are corrected as before.

Measured on one CPU machine: two islands, a 3.3M-parameter byte-level GPT on a C4 sample,
2,000 steps each with `H=50`, so 40 pushes per island, with the server's default HeLoCo
outer step. Held-out loss, lower is better:

| Push | Bytes a push | Before the correction fix | With it |
|------|-------------:|--------------------------:|--------:|
| int8 | 3.32 MB | 1.72 to 1.74 | 1.67 |
| `F=0.05` | 0.83 MB | 2.20 | 1.74 |
| `F=0.01` | 0.17 MB | 2.70 to 2.81 | 1.95 |

The int8 runs differ by about 0.07 from one run to the next. So most of what sparse pushes
cost under HeLoCo was the correction. What is left is the cost of sending less at equal
steps: under 0.1 at `F=0.05`, near that run-to-run spread, and about 0.3 at `F=0.01`. A
plain outer step (SGD, lr 0.7, no momentum) shows about the same gap: 1.59, 1.69 and 1.90. Pulls stayed 3.66 MB an exchange in
every run, so they are now most of the traffic. Sparse pushes stay off by default: a run
this short and small is not the convergence comparison a default needs.

## The optimizer inside each island

Islands train with the preset's AdamW unless `--optimizer=muon` is set. Muon then updates
every linear layer's weight inside the transformer blocks, and AdamW keeps the embeddings,
the output head, norms, biases, convolutions and Qwen3.5's linear-attention input
projection. A weight that packs several projections, like a fused query/key/value weight,
is updated one attention head at a time, as torchtitan's own Muon recipes do. MuLoCo,
from Meta and Mila, reports that Muon inside DiLoCo makes better pseudo-gradients than
AdamW as the number of islands grows, and that it works with quantized and streamed
exchanges.

Muon uses torchtitan's `DistMuon` with its defaults (momentum 0.95, Nesterov, 5
Newton-Schulz steps), and scales its update to AdamW's size, so the preset's learning rate
and weight decay carry over and `--lr` sets both. Its state, one momentum buffer per weight,
goes into saves and back on resume like AdamW's. It needs data parallelism only: tensor,
context and expert parallelism are refused, and so are LoRA runs, which train thin adapter
matrices rather than whole weights.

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
| `--fault_tolerance.fragment_sync_delay` | Inner steps to wait before blocking on a fragment's sync (the "tau" of the Streaming DiLoCo paper); 0 blocks at once. Improves overlap, costs quality. DiLoCo only: HeLoCo islands read `PF_FRAGMENT_SYNC_DELAY`, where 0 means the whole gap to the next send (see above). |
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
