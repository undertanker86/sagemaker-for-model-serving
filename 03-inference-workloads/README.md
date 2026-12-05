# 03 - Choosing an inference strategy per workload

Not every app needs an answer within a second. SageMaker offers four ways to serve the **same** model
(same container, same `model.tar.gz`, same `inference.py`); only the endpoint configuration and the way the
client sends requests change.

| | Real-time | Serverless | Asynchronous | Batch Transform |
|---|---|---|---|---|
| Client | waits for the answer | waits for the answer | gets a ticket, fetches the result later | starts a job on a dataset |
| Request / response | HTTP body | HTTP body | S3 in → S3 out | S3 dataset in → S3 files out |
| Max payload | 25 MB | 4 MB | 1 GB | per record, `MaxPayloadInMB` |
| Max processing time | 60 s | 60 s | 1 hour | per record; job runs for hours |
| Instances | ≥ 1, always on | none to manage (memory 1-6 GB, no GPU) | 0..N (can scale to 0) | created for the job, deleted after |
| Cold start | no | yes (first request after idle) | yes when at 0 instances | job start (minutes) |
| Billing | instance-hours | per ms of processing + requests | instance-hours while running | instance-hours of the job |
| VQA use case | chat app asking about a photo | internal tool used a few times a day | album of 200 photos, "which ones have a dog?" | label the whole image library every night |
| In this repo | parts 01-02 | **this part** | **this part** | postponed (quota 0) |

---

## Asynchronous inference

The SageMaker version of part 02 (async jobs) of the FastAPI repo: there, we wrote a queue, a worker thread,
a job store, `POST /v1/vqa/jobs` (202) and `GET /v1/vqa/jobs/{id}`. Here SageMaker provides all of that.

```
Client ──1. put request JSON──▶ s3://.../vqa/async-in/<uuid>.json
       ──2. invoke_endpoint_async(InputLocation)──▶ returns at once: InferenceId + OutputLocation
                                                     │
                       SageMaker internal queue ──▶ BLIP endpoint (MaxConcurrentInvocationsPerInstance=2)
                                                     │
Client ◀──3. poll S3 (or SNS notification)────────── s3://.../vqa/async-out/<id>.out   (errors: async-failed/)
```

| FastAPI repo (part 02) | SageMaker async |
|---|---|
| `queue.Queue` + worker thread | SageMaker internal queue |
| `POST /v1/vqa/jobs` → 202 + `job_id` | `invoke_endpoint_async` → `InferenceId` + `OutputLocation` |
| `GET /v1/vqa/jobs/{id}` (poll) | `head_object` on `OutputLocation` (poll) |
| webhook (`callback_url`) | SNS `SuccessTopic` / `ErrorTopic` (not scripted here) |
| one process, fixed size | auto scaling 0..N instances |

Why BLIP: it takes ~1.7 s per request on `ml.m5.xlarge`, too slow for the real-time SLO of part 02, fine when the
client does not wait. The model package is `Rejected` in the registry for `vqa-prod`, so `async_deploy.py` deploys
the S3 artifact directly.

### Run

```bash
python 03-inference-workloads/async_deploy.py          # ~4 min, endpoint vqa-blip-async (1 instance)
python 03-inference-workloads/async_invoke.py          # 8 yes/no questions
python 03-inference-workloads/async_autoscale.py       # scale 0..2 on the queue size
python 03-inference-workloads/async_autoscale.py --watch 45
python 03-inference-workloads/async_invoke.py --n 1 --max-wait 1200   # once it is at 0 instances
python cleanup.py
```

### Results (2026-12-05, ml.m5.xlarge, us-east-1)

```
Submitting 8 requests to vqa-blip-async
  invoke_endpoint_async returned in 361 ms on average (no answer yet, only where it will be: s3://.../vqa/async-out/b8e8....out)

question                                       answer   truth   model ms  waited s
Is there a dome at the top of the building?    yes      yes         1724       7.8
Does this white car have something dangling o  yes      yes         1883       7.2
Do you see marshmallows?                       no       no          1765       6.9
...
Is it a sunny day?                             no       no          1610       4.9
```

- The client is blocked for ~0.4 s (the call itself), not for the inference.
- 8 requests, 2 at a time on 1 instance: results arrive in 5-8 s, the queue absorbs the burst.

### Scale to zero

An async endpoint can run **0 instances** when its queue is empty (a real-time endpoint cannot go below 1).
`async_autoscale.py` registers two policies:

1. **Target tracking** on `ApproximateBacklogSizePerInstance` (queued requests per instance), target 2:
   adds instances when the queue grows, removes them when it stays empty, down to `MinCapacity=0`.
2. **Step scaling from zero**, triggered by a CloudWatch alarm on `HasBacklogWithoutCapacity`:
   with 0 instances the "per instance" metric cannot be computed, so policy 1 alone would never scale out again.

Results (`--watch` prints every ~30 s: endpoint status, current/desired instances, queued requests, scaling events):

```
  time  status     instances  backlog  scaling activity
    3s  InService     1/1           -       <- policies registered, queue empty
  135s  InService     1/1           0
 1060s  InService     1/1           0
 1093s  InService     1/1           0  Setting desired instance count to 0.   <- ~18 min of empty queue
 1126s  Updating      0/0           0
 1192s  InService     0/0           0       <- 0 instances: costs nothing
 1252s                                      <- 1 request submitted (async_invoke.py --n 1)
 1326s  InService     0/0           1       <- metric shows 1 queued request, still 0 instances
 1458s  InService     0/0           1  Setting desired instance count to 1.   <- HasBacklogWithoutCapacity alarm
 1492s  Updating      0/1           1       <- new instance starting (pull image, load BLIP)
 ...
question                                       answer   truth   model ms  waited s
Is there a dome at the top of the building?    yes      yes         1853     443.9
```

- **Scale in to 0** took ~18 min of empty queue: target tracking waits for ~15 consecutive low datapoints before
  removing capacity, to avoid flapping.
- **Scale out from 0**: the request waited **7.4 min** in the queue (~3.5 min for the metric + alarm, ~4 min to
  start an instance and load the model), then took 1.9 s of inference. Nothing was lost: the request was simply
  queued until capacity existed.
- This is the trade-off of scale to zero: no cost while idle, minutes of latency for the first request after idle.
  Fine for "results in a few minutes" jobs, not for a chat app (use real-time, or async with `MinCapacity=1`).
- A first attempt sent the request while the endpoint was still `Updating` towards 0: the old instance was still
  draining and answered in 6 s. Wait for `InService` with 0 instances to see the real cold start.

Cost of this part: ~45 min of one `ml.m5.xlarge` (~0.2 USD). `cleanup.py` also removes the auto scaling
registration and the alarm.

---

## Serverless inference

Same ViLT model, container and `inference.py` as part 01. Only the EndpointConfig changes:

```python
# real-time (part 01)
{"VariantName": "AllTraffic", "ModelName": m, "InstanceType": "ml.m5.xlarge", "InitialInstanceCount": 1}
# serverless (serverless.py)
{"VariantName": "AllTraffic", "ModelName": m, "ServerlessConfig": {"MemorySizeInMB": 3072, "MaxConcurrency": 5}}
```

- No instance to choose. CPU share grows with memory. AWS allows 1024-6144 MB, but this account is limited to
  **3072 MB per endpoint**. Service Quotas does not list that limit; it only appears in the `ResourceLimitExceeded`
  error of `CreateEndpoint`.
- `MaxConcurrency` is how many requests run at the same time. Above that, requests are rejected with
  `ThrottlingException`, not queued. The account total is 10 (see `00-setup/check_quota.py`).
- The client code is unchanged: `invoke_endpoint` with the same JSON body.

### Run

```bash
python 03-inference-workloads/serverless.py --deploy    # ~3 min
python 03-inference-workloads/serverless.py --measure   # cold start, warm, burst of 10
python 01-deploy-endpoint/deploy_boto3.py               # real-time endpoint, for the comparison
python 03-inference-workloads/compare_modes.py          # same 30 eval requests to both
python cleanup.py --prefix vqa-vilt-rt --yes            # real-time is billed per hour: delete it first
python 03-inference-workloads/serverless.py --cold      # after ~20 min without traffic
python cleanup.py
```

### Results (2026-12-05, us-east-1, client in Vietnam)

`serverless.py --measure`:

```
1) first request after deploy (cold start: SageMaker starts compute, pulls image, loads model)
   client     7427 ms   model   1453 ms   ok
2) 10 requests right after (warm)
   client median   1194 ms, max   1305 ms; model mean    714 ms
3) burst of 10 parallel requests (MaxConcurrency=5)
   ok 9, errors 1 ['ThrottlingException']
   client median   7774 ms, max  24907 ms
```

`compare_modes.py` (30 yes/no questions from the part 02 eval set, warm, sequential):

```
mode        client p50 client p95 model mean
real-time          933       1009        418     (ml.m5.xlarge, 4 vCPU)
serverless        1180       1273        653     (3 GB)

Estimated cost per month (30 days), serverless billed 0.65 s x 3 GB per request
requests/day  real-time 1 instance  serverless
         100                 166 $      0.12 $
       1,000                 166 $      1.18 $
      10,000                 166 $     11.82 $
     100,000                 166 $    118.17 $
```

After 21 min without traffic (`--cold`, run twice):

```
single request: client    25187 ms   model    808 ms   ok    <- worker was reclaimed: cold start
single request: client     2621 ms   model    640 ms   ok    <- warm again
```

What this shows:

- **Warm latency**: serverless is ~250 ms slower (650 vs 420 ms of model time). 3 GB gives less CPU than 4 dedicated vCPUs.
- **Cold start**: the first request after deploy took 7.4 s, and the first after 21 min idle took **25 s** (model only 0.8 s). A real-time endpoint never has
  this because its instance is always running.
- **Burst**: 10 parallel requests with `MaxConcurrency=5`. Each extra parallel request needs another compute copy,
  and each copy starts cold (median 7.8 s, slowest 25 s). One request got `ThrottlingException`, so the client must
  retry. Real-time handles this traffic with autoscaling (part 05).
- **Cost**: real-time costs 166 USD/month whatever the traffic. Serverless costs nothing while idle and ~0.04 USD per
  1,000 requests. At this model's speed, serverless is cheaper up to ~140k requests/day. Before that point, latency
  and cold starts are usually what decides. Prices are approximate constants in `compare_modes.py`.

---

## Choosing a strategy

Start from what the client can accept, then from the traffic:

```
Must the client get the answer in the same HTTP call?
├─ no ── one request at a time, results in seconds to minutes? ──▶ Asynchronous (scale to 0 when idle)
│        a whole dataset, on a schedule?                         ──▶ Batch Transform
└─ yes ─ payload > 4 MB, needs a GPU, or no cold start allowed? ──▶ Real-time
         steady traffic all day?                                ──▶ Real-time (+ autoscaling, part 05)
         rare or bursty traffic, a few seconds on the first call OK? ──▶ Serverless
```

| Scenario for the VQA app | Choice | Reason (measured above) |
|---|---|---|
| Chat app, users ask about a photo, P95 < 1.5 s, traffic all day | Real-time, ViLT | p95 1.0 s, no cold start |
| Internal labelling tool, a few dozen questions per day | Serverless, ViLT | ~0 USD instead of 166 USD/month; a cold start of a few seconds is acceptable |
| "Which of my 200 photos contain a dog?", answer by e-mail | Async, BLIP | client returns in 0.4 s; BLIP is more accurate on yes/no and its 1.7 s does not matter; 0 instances when idle |
| Re-label the whole image library every night | Batch Transform | no endpoint at all between runs (postponed here: quota 0) |
| Same as chat app but with BLIP | Real-time on GPU | 1.7 s on CPU is too slow; serverless has no GPU |

## Batch Transform

Postponed: the account quota for transform jobs is 0 (see `code_to_do.md`). `inference.py` already accepts a list
of items, so a batch job can reuse the same model artifact without code changes.


Lúc 10:00:00.000, có 7 người gửi request gần như cùng lúc (mỗi request = 1 ảnh + 1 câu hỏi):

  người A ─▶ worker 1  ┐
  người B ─▶ worker 2  │
  người C ─▶ worker 3  ├─ 5 request chạy song song, mỗi worker là một bản model riêng có 3 GB RAM
  người D ─▶ worker 4  │
  người E ─▶ worker 5  ┘
  người F ─▶ ThrottlingException  ┐ vượt giới hạn 5 → bị từ chối ngay, không xếp hàng
  người G ─▶ ThrottlingException  ┘

  Endpoint serverless (MemorySizeInMB=3072, MaxConcurrency=5)

  worker 1                 worker 2                 ... tối đa 5 worker
┌──────────────────┐     ┌──────────────────┐
│ container HF     │     │ container HF     │
│ inference.py     │     │ inference.py     │
│ ViLT trong RAM   │     │ ViLT trong RAM   │   ← mỗi worker nạp model riêng
│ RAM: 3 GB        │     │ RAM: 3 GB        │   ← MemorySizeInMB áp cho TỪNG worker
│ CPU: theo 3 GB   │     │ CPU: theo 3 GB   │
└──────────────────┘     └──────────────────┘
   xử lý 1 request          xử lý 1 request