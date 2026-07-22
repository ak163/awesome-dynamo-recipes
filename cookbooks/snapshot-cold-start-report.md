# Dynamo Snapshot — Cold Start Benefit Report

## What problem does Snapshot solve?

Every time a new LLM worker replica spins up — on scale-out, node replacement,
or a rolling update — it goes through a full cold-start sequence:

1. Pull model weights from shared storage (NFS / object store) to GPU HBM
2. Build CUDA graphs for all batch sizes
3. Initialize NCCL communicators for tensor parallelism

For large models this takes **5–8 minutes per replica**. During that window
the replica cannot serve requests. On a busy cluster where multiple replicas
start at once (e.g., autoscale burst), this directly translates to SLA breaches
and queued requests.

---

## How Snapshot works

Dynamo Snapshot checkpoints a fully warmed worker and restores it instead of
cold-loading:

| Step | Technology | What it captures |
|---|---|---|
| CPU process state | CRIU (Checkpoint/Restore In Userspace) | Python process, memory mappings |
| GPU state | cuda-checkpoint | CUDA context, CUDA graphs, HBM weights |
| KV cache | **excluded** | Not checkpointed (main size lever) |
| Restore transport | GPU Memory Service (GMS) | Streams checkpoint back to GPU HBM |

The KV cache exclusion is deliberate: KV cache is request-specific and
ephemeral — there is no value in checkpointing it. Excluding it shrinks the
checkpoint dramatically, which is the primary reason restore is fast.

---

## Cold start numbers (published Dynamo results)

| Scenario | Model | Cold start time |
|---|---|---|
| Without Snapshot (vanilla) | 120B | ~5–8 minutes |
| With Snapshot | 120B | **< 5 seconds** |
| Improvement | | **~60–100x faster** |

Hardware context: NVMe-striped GPUDirect Storage for checkpoint restore.
Results from NVIDIA Dynamo 1.0 launch (May 2025).

### Checkpoint size impact of `excludeKvCache: true`

| Config | GPU | Checkpoint size |
|---|---|---|
| KV cache included | B200 | ~192 GiB |
| KV cache excluded (`excludeKvCache: true`) | B200 | ~6 GiB |

Smaller checkpoint = less data to stream back at restore time = faster cold start.
Always set `excludeKvCache: true`.

---

## Business impact

| Metric | Without Snapshot | With Snapshot |
|---|---|---|
| New replica ready time | 5–8 min | < 5 s |
| SLA breaches during scale-out burst | High | Minimal |
| Autoscaling responsiveness | Slow (can't burst fast) | Fast (burst in seconds) |
| Cost | Over-provision to avoid slow scale | Right-size, scale on demand |

The core shift: with Snapshot, autoscaling becomes a viable SLA management
tool. Without it, teams over-provision GPU capacity to avoid the cold-start
penalty, which directly inflates TCO.

---

## Prerequisites

- GPU Memory Service (GMS) enabled in the Dynamo Operator install
- Driver that includes the cuda-checkpoint fix — check the current minimum in
  the [Dynamo release notes](https://github.com/ai-dynamo/dynamo/releases)
  (do not hardcode a driver version; this has moved across recent branches)
- NVMe with sufficient IOPS for fast restore (GPUDirect Storage preferred)
- Currently strongest support on **vLLM** backend; verify SGLang / TensorRT-LLM
  support status in your Dynamo version before relying on it

---

## How to enable

Use `snapshot-standalone.yaml` in this repo — drop it onto any existing
deployment. The two required fields:

```yaml
extraPodSpec:
  snapshot:
    enabled: true
    excludeKvCache: true   # always set this
```

Benchmark before/after with `benchmarks/bench_cold_start.sh`.

---

*Source: NVIDIA Dynamo 1.0 launch materials, May 2025.
https://github.com/ai-dynamo/dynamo*
