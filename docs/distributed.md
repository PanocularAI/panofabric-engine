# Fault tolerant, decentralized, and heterogeneous training

Integrating TorchTitan with TorchFT builds a modular and extensible training pipeline that supports fault-tolerant, decentralized training. TorchFT provides resilience for distributed setups that replicate model weights, such as Distributed Data Parallel (DDP) or Hybrid Sharded Data Parallel (HSDP) configurations. When integrated into TorchTitan, TorchFT allows training jobs to automatically recover and continue even if one or more nodes fail. For detailed implementation and usage instructions, see the [TorchFT](https://github.com/meta-pytorch/torchft) repository.

## How It Works
In decentralized training, multiple replica groups are launched—each representing a separate training instance responsible for maintaining a replica of the model weights. If one replica group fails, others continue training without losing synchronization or weight consistency.

For example, to run HSDP training across two machines with eight GPUs each, where weights are sharded within each node (a 2×8 device mesh), you can set the following configuration:

```bash
--data_parallel_replica_degree=2
--data_parallel_shard_degree=4
```

In a conventional training setup, a node or trainer failure would force a full restart from the latest checkpoint—causing downtime and resource inefficiency.

## TorchFT Advantage
With TorchFT, the system becomes fault-tolerant at the per-step level. You can launch two training instances, each managing 8 GPUs and coordinated via TorchFT. In this setup, if one replica group fails, the other can continue training seamlessly while the failed group recovers in the background.

This design:

- Minimizes recovery time and resource waste
- Prevents full-job restarts after hardware or node failures
- Ensures continuous training progress even under partial system degradation


## Launching an example decentralized training
To launch decentralized training using TorchFT with TorchTitan, you need to launch a lighthouse engine to enable fault-tolerance and heartbeating and execute training replicas on different clusters/islands. Therefore, you need to run the following three commands in different shell sessions:

1. Launch TorchFT lighthouse:
```bash
RUST_BACKTRACE=1 uv run torchft_lighthouse --bind=<ip>:<port> --min_replicas 1 --quorum_tick_ms 100 --join_timeout_ms 10000
```

| Parameter         |   Description |
| -------------     |  ------------ |
| --bind            | Lighthouse server bind address and port. e.g. `10.0.0.1:29510`            |
| --min_replicas    | Minimum number of training replicas that can be active at each time.      |
| --quorum_tick_ms  | The interval at which the quorum is checked.             |
| --join_timeout_ms | The timeout for joining the quorum. By slow network connection, you may need to set a higher value.             |

NOTE: You may run lighthouse on one of the worker nodes as well. However, In a real-world scenario, it is best to host the lighthouse engine on a server which you are certain about its stability and reliablity. A cpu-only server suffice.

2. Launch the training instances via the following command on different clusters (islands):

```bash
TORCHFT_LIGHTHOUSE=http://10.0.0.1:29510 \
NGPU=8 \
LOCAL_ADDR=10.0.0.2 \
MASTER_ADDR=10.0.0.2 \
MASTER_PORT=29500 \
NNODES=1 \
ISHOST=yes \
MODULE="models.llama3" \
CONFIG_NAME="llama3_8b" \
uv run ./run_train.sh --fault_tolerance.enable --fault_tolerance.replica_id=0 --fault_tolerance.group_size=2
```

**Note:** The command above only works on Nvidia islands. For heterogenous training read the following. 

**Note:** You can also run all services for debugging purposes on a single node, by just setting the right number of GPUs e.g., `NGPU=2 CUDA_VISIBLE_DEVICES=0,1`. 

### Checking the nodes first

Before `run_train.sh`, you can check each node of an island with the same variables:

```bash
NGPU=8 NNODES=2 MASTER_ADDR=10.0.0.2 MASTER_PORT=29800 LOCAL_ADDR=10.0.0.3 ISHOST=false \
python -m panoengine.preflight
```

It refuses a node whose GPUs show uncorrectable memory errors, a pending or failed memory
row remap, or fewer GPUs than `NGPU`. It then runs a short NCCL all-reduce across all the
island's GPUs and reports its bus bandwidth. On an island of several nodes, it refuses a node
that has an active InfiniBand port when NCCL picks plain TCP sockets instead, unless
`NCCL_IB_DISABLE=1` or `NCCL_NET=Socket` asks for TCP. Use a port of its own for
`MASTER_PORT`, not the trainer's. It prints one line, `PFPREFLIGHT {...}` (JSON),
and exits 1 when a check fails. It takes a few seconds on a healthy node. The module's header
comment lists what it checks and what it skips.

### Explanation

#### Environment variables:
* `TORCHFT_LIGHTHOUSE` is the address of the Lighthouse server.
* `LOCAL_ADDR` is the ip/hostname of each compute node in an island.
* `MASTER_ADDR` is the ip/hostname of the master node in the island.
* `NNODES` is the number of nodes/island. It is NOT the number of nodes across the whole decentralized training setup.
* `ISHOST` should be set to true on the master node in the island. On remaining nodes in the island should be set to `false`.
* `GLOO_SOCKET_IFNAME` is the network card name for external communication. e.g., `tailscale0` for using tailscale vpn.
* `NCCL_SOCKET_IFNAME` is the network card name for external communication. e.g., `tailscale0` for using tailscale vpn.

#### Arguments:
* `--fault_tolerance.enable` enables TorchFT decentralized and fault-tolerance training.
* `--fault_tolerance.group_size=2` tells TorchTitan that there are two replica groups. Specify the max number of training islands here.
* `--fault_tolerance.replica_id=1` tells TorchTitan that the replica ID of this instance is 1. Each island should have a unique replica id. Note that the alive replica group with the smallest replica ID will perform checkpointing saving.
* `--fault_tolerance.use_pg_checkpoint_transport = true` Setting this flag ensures that the underlying process group is responsible for the checkpoint transport. Mostly needd for heterogenous training (AMD+Nvidia).
* `--fault_tolerance.rank0_synchronization_only = true` enables support for heterogeneity w.r.t. different number of GPUs per island.
* `--fault_tolerance.copy_pseudogradients_to_cpu = true` copies all pseudogradients to the CPU before the outer step. 

Within the training config of each model, such as `models/llama3/config_registry.py`, you can see the training configuration for Diloco-based training, that do not require per-step synchronization and the replica groups can synchronize weights every N steps.

```python
fault_tolerance=FaultTolerance(
    enable=True,
    sync_steps=10,
    num_fragments=2,
    semi_sync_method="diloco",
    process_group="gloo",
    process_group_timeout_ms=10000,
),
```

By changing `sync_steps` you can define after how many inner steps, an outer optimization will be performed among all replicas in the decentralized training. Also, if the network is unstable, you may want to increase the `process_group_timeout_ms` to a higher value.

Note: If you encounter network problems or transport errors during the outer step, please set `use_pg_checkpoint_transport = true`. Setting this flag ensures that the underlying process group is responsible for the checkpoint transport.

### Heterogeneous configurations
We support heterogeneous configurations (i.e., different numbers of GPUs per island) by synchronizing via rank 0. Setting `rank0_synchronization_only=True` in the `FaultTolerance` config enables this. Ensure that the model is not split into fragments (i.e., `num_fragments=1`) when using heterogeneous configurations.

```python
fault_tolerance=FaultTolerance(
    enable=True,
    sync_steps=10,
    num_fragments=1,
    semi_sync_method="diloco",
    process_group="gloo",
    process_group_timeout_ms=10000,
    rank0_synchronization_only=True,
),
```

Note: Due to a bug when using process groups with the Gloo backend on AMD GPU tensors, please set `copy_pseudogradients_to_cpu=True`. This workaround copies all pseudogradients to the CPU before the outer step.

```python
fault_tolerance=FaultTolerance(
    enable=True,
    sync_steps=10,
    num_fragments=1,
    semi_sync_method="diloco",
    process_group="gloo",
    process_group_timeout_ms=10000,
    rank0_synchronization_only=False,
    copy_pseudogradients_to_cpu=True,
    use_pg_checkpoint_transport=True,
),
```
