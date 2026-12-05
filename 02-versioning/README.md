# 02 - Model versioning and deployment

**Scenario.** Our app mostly receives yes/no questions ("Is there a dog?", "Is the light red?").
v1 (ViLT) is in production. The team evaluated BLIP and found it clearly better on yes/no questions, but ~3.7x
slower. They want to ship it as v2 **without interrupting the service**, and be able to go back to v1 at any time.

## Vocabulary

| Thing | What it is | Here |
|---|---|---|
| Model artifact | `model.tar.gz` on S3 (weights + `code/inference.py`) | `vqa/models/vilt/v1/`, `vqa/models/blip/v2/` |
| Model Package Group | a model "family" in the Model Registry, holds every version | `vqa-models` |
| Model Package | one registered version: image + artifact + metadata + metrics + **approval status** | #1 = v1, #2 = v2 |
| SageMaker Model | deployable object; here it points to a Model Package | `vqa-v2-<time>` |
| EndpointConfig | which Model, instance type, instance count | `vqa-prod-v2-<time>` |
| Endpoint | the running service; an update = switch to another EndpointConfig | `vqa-prod` |

Lifecycle of a version:

```
package + upload ──▶ register ──▶ PendingManualApproval ──approve──▶ Approved ──deploy──▶ live on vqa-prod
                       (+ eval metrics)                  └──reject───▶ Rejected (never deployed / rolled back)
```

## Steps

From the project root:

```bash
# 1. Model v2 (BLIP): download, test locally, package
python 02-versioning/download_blip.py                  # ~1.5 GB
python 02-versioning/package_v2_blip.py                # -> s3://.../vqa/models/blip/v2/model.tar.gz

# 2. Evaluate v1 and v2 on the same questions (locally, free)
python 02-versioning/prepare_eval_set.py               # 100 yes/no questions from VQA v2 val (COCO images)
python 02-versioning/evaluate_versions.py              # -> results/eval_v1.json, eval_v2.json

# 3. Register both versions with their metrics, approve v1, deploy it
python 02-versioning/register_models.py
python 02-versioning/approve.py v1 --reason "baseline"
python 02-versioning/deploy_from_registry.py --version v1      # creates vqa-prod (2 instances)

# 4. Approve v2 and roll it out with a canary (watch it with traffic.py in another terminal)
python 02-versioning/traffic.py --minutes 16                   # terminal 2
python 02-versioning/approve.py v2 --reason "better on yes/no"
python 02-versioning/deploy_from_registry.py --strategy canary --bake-seconds 300

# 5. Roll back to v1 (manual): reject v2, redeploy the newest Approved version
python 02-versioning/approve.py v2 --reject --reason "too slow for our SLO"
python 02-versioning/deploy_from_registry.py --strategy all-at-once

# 6. Automatic rollback: a latency alarm stops the canary
python 02-versioning/approve.py v2 --reason "retry with SLO guard"
python 02-versioning/deploy_from_registry.py --strategy canary --latency-slo-ms 1000

python cleanup.py
```

## Evaluation: same data, same metric

`prepare_eval_set.py` picks 100 yes/no questions (fixed seed, one per image) from the VQA v2 validation split;
each has 10 human answers. `evaluate_versions.py` runs each version's own `inference.py` locally, one request
at a time, and scores with the VQA accuracy `min(#humans who gave that answer / 3, 1)`.

| version | model | accuracy (yes/no) | mean latency (laptop CPU) | p95 |
|---|---|---|---|---|
| v1 | ViLT | 0.940 | 139 ms | 163 ms |
| v2 | BLIP | **0.997** | 520 ms | 543 ms |

The numbers are stored on each Model Package (`CustomerMetadataProperties` + full report on S3 via
`ModelMetrics`), so the approval decision is made from data, visible in the registry:

```
  #   label  model  status                 acc yes/no  mean ms  description
  1   v1     vilt   Approved                     0.94    139.2  baseline, already validated in part 01
  2   v2     blip   Approved                   0.9967    520.1  yes/no accuracy 0.997 vs 0.940; latency x3.7 accepted
```

Caveat: ViLT and BLIP were both fine-tuned on VQA v2 train+val, so the absolute accuracies are optimistic.
What matters here is comparing versions on identical data.

Data: VQA v2 (https://visualqa.org, annotations CC BY 4.0) and COCO val2014 images (https://cocodataset.org,
Flickr photos under Creative Commons licenses), used for teaching. Images are downloaded at run time, not stored
in the repo.

## Deployment strategies

`deploy_from_registry.py` never touches S3 paths: it asks the registry for a package (newest Approved, or
`--version`), creates a Model from it, and then:

- **first deployment**: `create_endpoint`;
- **next deployments**: `update_endpoint` with a **blue/green** `DeploymentConfig`. SageMaker builds a new
  fleet (green) next to the current one (blue), shifts traffic, and deletes blue only at the end. The endpoint
  name and URL never change, and requests keep being served during the whole update.

| Strategy | Traffic shift | Use when |
|---|---|---|
| `ALL_AT_ONCE` | 100% to green after it is healthy | low risk changes, rollbacks |
| `CANARY` | a slice of the traffic to green for `--bake-seconds`, then the rest | new model versions |
| `LINEAR` (not scripted) | several equal steps | big fleets |

Why 2 instances: a canary may use at most 50% of the fleet. With 1 instance, there is no canary possible.
With 2, the canary is 1 instance, i.e. ~50% of the traffic. A 10% canary would need 10 instances.

Rollback:

- **manual**: reject the bad version in the registry → the previous Approved version becomes "newest Approved"
  → deploy it (`ALL_AT_ONCE`, another blue/green update, so still no downtime);
- **automatic**: `--latency-slo-ms` creates a CloudWatch alarm on the max `ModelLatency`; it is attached to the
  update (`AutoRollbackConfiguration`). If it fires during the canary bake, SageMaker sends all traffic back to
  blue and deletes green.

Note: the Hugging Face container returns every exception as HTTP 400, so an alarm on `Invocation5XXErrors`
would never fire for errors raised in `inference.py`. A latency alarm is both realistic and reliable here.

## Results (2026-12-05, ml.m5.xlarge x2, us-east-1)

`traffic.py` sent ~1 request/s during every update and printed, every 30 s, which version answered.
`errors` stayed at **0** in all three updates: the endpoint never stopped serving.

**1. Canary v1 → v2** (`--strategy canary --bake-seconds 300`): 9.6 min, v2 live.

```
  time  endpoint   per-version: requests (mean model ms)            errors
   32s  Updating   v1-vilt:  30 (   435 ms)                         0    <- green fleet being created
  217s  Updating   v1-vilt:  30 (   414 ms)                         0
  248s  Updating   v1-vilt:  20 (   423 ms)   v2-blip:   5 (  1685 ms) 0    <- canary starts (1 of 2 instances)
  375s  Updating   v1-vilt:  12 (   419 ms)   v2-blip:  10 (  1651 ms) 0    <- baking: ~50/50
  531s  Updating   v1-vilt:   9 (   393 ms)   v2-blip:  11 (  1652 ms) 0
  563s  Updating   v2-blip:  14 (  1700 ms)                         0    <- all traffic on v2
  596s  InService  v2-blip:  13 (  1655 ms)                         0    <- blue fleet deleted
```

On the endpoint, BLIP takes ~1650 ms vs ~420 ms for ViLT (laptop: 520 vs 139 ms): the 2 vCPU-cores of an
`ml.m5.xlarge` are shared by 4 model-server workers.

**2. Manual rollback v2 → v1** (`approve.py v2 --reject` then `--strategy all-at-once`): 4.4 min.
The registry decides what "latest Approved" means, so deploying again picks v1 without naming it:

```
  2   v2     blip   Rejected                   0.9967    520.1  rollback: p95 latency too high for SLO
  220s  Updating   v2-blip:  14 (  1632 ms)                         0
  250s  Updating   v1-vilt:  18 (   450 ms)   v2-blip:   6 (  1640 ms) 0    <- switch, all at once
  282s  InService  v1-vilt:  34 (   433 ms)                         0
```

**3. Automatic rollback** (v2 approved again, `--strategy canary --latency-slo-ms 1000`): 7.7 min, v1 kept.

```
Alarm vqa-prod-model-latency-slo: Max ModelLatency > 1000 ms over 1 min -> automatic rollback
  561s  Updating   v1-vilt:   8 (   420 ms)   v2-blip:  10 (  1856 ms) 0    <- canary: v2 breaks the SLO
  720s  Updating   v1-vilt:   7 (   433 ms)   v2-blip:  10 (  1806 ms) 0    <- alarm fires (metrics lag 1-2 min)
  782s  InService  v1-vilt:  29 (   426 ms)   v2-blip:   2 (  1784 ms) 0
  813s  InService  v1-vilt:  34 (   431 ms)                         0    <- back to v1 only
ROLLED BACK: endpoint still runs vqa-prod-v1-20261205-151152
Reason: One or more configured alarm for automatic rollback deployment is in ALARM state: [vqa-prod-model-latency-slo].
```

Only the canary half of the traffic ever saw v2, for ~3 minutes, then SageMaker reverted on its own.
Afterwards v2 is marked `Rejected` in the registry with the reason, so the history explains what happened:

```
  #   label  model  status                 acc yes/no  mean ms  description
  1   v1     vilt   Approved                     0.94    139.2  baseline, already validated in part 01
  2   v2     blip   Rejected                   0.9967    520.1  auto rollback: max ModelLatency > 1000 ms SLO during canary
```

Cost of the whole part: ~1 hour of 2-4 `ml.m5.xlarge` instances, under 1 USD. `cleanup.py` deletes the endpoint,
configs, models and the alarm; the Model Registry (free) and S3 artifacts are kept.
