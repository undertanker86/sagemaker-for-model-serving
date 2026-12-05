# 04 - Monitoring and auto scaling a real-time endpoint

Part 04 of the FastAPI repo load-tested our own server with Locust. Here the same load test runs against a SageMaker
real-time endpoint (ViLT, `ml.m5.xlarge`). We read what SageMaker reports to CloudWatch, find errors in the logs,
then turn on auto scaling and replay the exact same load to compare.

## What to measure

| Metric | Meaning | Where |
|---|---|---|
| Latency | time for one request | Locust (client side), `ModelLatency` (CloudWatch) |
| Throughput | successful requests per second | Locust, `Invocations` per minute |
| **P95 latency** | 95% of requests are faster than this; SLOs are written on P95, not on the average | Locust per request, `ModelLatency` p95 |
| Error rate | failed / all requests | Locust, `Invocation4XXErrors`, `Invocation5XXErrors` |
| Saturation | how busy the machine is | `CPUUtilization`, `MemoryUtilization` |

Three latencies, from the outside in:

```
client ms   = network Vietnam <-> us-east-1 (~0.5 s) + SageMaker front end + ModelLatency
ModelLatency    = time inside the container, INCLUDING waiting in the model server queue      (CloudWatch, µs)
OverheadLatency = what SageMaker itself adds around the container (~8 ms here)                 (CloudWatch, µs)
latency_ms      = only predict_fn, measured by our inference.py (does not see the queue)
```

SageMaker sends these metrics without any code on our side, per endpoint and variant, with 1-minute resolution.

## Files

| File | Role |
|---|---|
| `locustfile_sagemaker.py` | Locust user calling `invoke_endpoint` (ported from `locustfile_sync.py`); load shape from stages; every request saved to CSV |
| `run_load_test.py` | `--scenario ramp|spike --label X`: runs Locust headless, samples the instance count every 15 s, prints per-stage and per-minute tables |
| `cloudwatch_metrics.py` | `get_metric_data` for the run's time window, per-minute table and plot |
| `logs_errors.py` | Logs Insights query on `/aws/sagemaker/Endpoints/<name>`; `--send-bad N` sends invalid requests first |
| `autoscaling.py` | `--target N` register 1..4 instances with target tracking; `--status`; `--remove` |
| `compare_scaling.py` | same scenario before / after auto scaling: P95, throughput, errors, instances, cost; plot |

## Run

```bash
python 01-deploy-endpoint/deploy_boto3.py                           # vqa-vilt-rt, 1 x ml.m5.xlarge
python 04-monitoring/run_load_test.py --scenario ramp --label ramp_1instance   # 10 min
python 04-monitoring/cloudwatch_metrics.py --label ramp_1instance
python 04-monitoring/run_load_test.py --scenario spike --label before          # 28 min, 1 instance
python 04-monitoring/autoscaling.py --target 250
python 04-monitoring/run_load_test.py --scenario spike --label after           # 28 min, auto scaling
python 04-monitoring/compare_scaling.py
python 04-monitoring/logs_errors.py --send-bad 3
python cleanup.py                                                    # also removes the auto scaling
```

Cost of the whole part: ~1.6 instance-hours, about 0.4 USD.

---

## Results (2026-12-05, us-east-1, Locust on a laptop in Vietnam)

### 1. Ramp: where does one instance saturate?

```
users  req/s    p50    p95  model  err %     (client ms; "model" = latency_ms of inference.py)
    1    0.8    911    977    402    0.0
    5    3.6   1046   1305    535    0.0
   10    5.1   1651   1967    769    0.0
   20    5.2   3563   3854    762    0.0
   40    4.8   7614   7937    781    0.0
```

CloudWatch for the same run (`cloudwatch_metrics.py`, plot in `results/ramp_1instance_cloudwatch.png`):

```
  UTC  invocations  ModelLatency avg  p95   Overhead  4xx 5xx   CPU %  Mem %
18:01          216               565   797         8    0   0     114     15
18:03          302              1161  1449         8    0   0     285     15
18:05          308              3048  3419         7    0   0     385     16
18:07          302              7093  7407         7    0   0     390     16
```

- **Capacity of one `ml.m5.xlarge`: ~5.2 req/s (~310 per minute).** Above that, throughput stays flat and only latency
  grows: twice the users, twice the P95.
- **No errors**, even at 40 users: requests queue inside the container instead of failing. Overload shows up as
  latency, so an alarm on errors alone would never fire here.
- **CPU ~390%** (4 vCPU fully busy), memory 16%: this model on this instance is CPU-bound. A bigger instance or more
  instances help; more memory does not.
- **ModelLatency 7 s while `latency_ms` is 0.8 s**: the difference is the time spent waiting in the model server
  queue. `latency_ms` measured inside `predict_fn` would make the endpoint look healthy; `ModelLatency` does not.
  The model server runs several workers (`W-model-2`, `W-model-3`, ... in the logs), so requests run in parallel and
  `latency_ms` itself grows from 400 to 780 ms as they share the CPU.

### 2. Auto scaling configuration

Target tracking on `SageMakerVariantInvocationsPerInstance`, **target 250 per instance per minute**, 1..4 instances:

- 250 is ~80% of the measured capacity (310): one instance at 5 users (~225/min, P95 1.3 s) does not scale; a burst does.
- A first try with 200 was too low: 5 users already make ~225/min, so it would scale even at normal load.
- Application Auto Scaling creates two CloudWatch alarms for the policy: `AlarmHigh` (above target for 3 minutes)
  and `AlarmLow` (below 90% of target for 15 minutes). Scaling in is deliberately slower than scaling out.

### 3. Same load before and after auto scaling

Scenario `spike`: 5 users for 3 min, **20 users for 20 min**, 5 users for 5 min. Plot: `results/compare_scaling.png`.

```
min users | before: req/s    p95 inst | after: req/s    p95 inst
  2     5 |           3.6   1307    1 |          3.8   1206    1
  3    20 |           5.3   3853    1 |          5.4   3744    1     <- burst starts
 10    20 |           5.2   3975    1 |          5.3   3737    1
 11    20 |           5.6   3637    1 |          5.8   3684    2     <- 1st extra instance in service
 13    20 |           5.3   3672    1 |         10.1   2531    2
 17    20 |           5.2   3912    1 |         12.5   1910    3
 22    20 |           5.2   3891    1 |         13.8   1663    4
 24     5 |           3.8   1221    1 |          3.9   1135    4     <- burst over, still 4 instances
```

```
Busiest stage (20 users)   req/s    p50    p95  err %
before   first 10 min        5.4   3441   3714    0.0
before   after 10 min        5.2   3501   3809    0.0
after    first 10 min        5.8   3452   3683    0.0
after    after 10 min       11.6   1284   2386    0.0

Cost of the run   before 0.47 instance-hours = 0.11 USD (max 1)   after 1.04 instance-hours = 0.24 USD (max 4)
```

Timeline of the `after` run (burst at 18:40:52):

```
18:46:06  scaling decision 1 -> 2   (+5.2 min: metrics arrive per minute, AlarmHigh needs 3 minutes above target)
18:49:13  2nd instance in service   (+3.1 min: start instance, pull image, load model)
18:51:06  decision 2 -> 3, in service 18:54:39
18:56:06  decision 3 -> 4, in service 18:59:18   (18.5 min after the burst started)
```

What this shows:

- **Without auto scaling** the endpoint served 5.2 req/s whatever the demand; P95 stayed at ~3.7 s for 20 minutes.
- **With auto scaling** throughput went 5.3 → 10 → 12.5 → 13.8 req/s and P95 3.7 → 2.5 → 1.9 → 1.7 s. No errors
  in either run.
- **Scaling is slow**: the first extra instance took **8.4 min** after the burst (5 min to decide, 3 min to start).
  For the first 8 minutes, both runs are identical. Auto scaling handles traffic that grows over minutes or hours,
  not a spike of a few minutes. For known peaks, raise `MinCapacity` beforehand (scheduled scaling).
- **One instance at a time**: target tracking computes `desired = current × metric / target`. A saturated instance
  cannot report more than ~310 invocations/min, whatever the real demand, so it sees 310/250 and asks for 2, not 4.
  Each step then waits for the endpoint update (~3-5 min). Reaching 4 took 18.5 min.
- **Cost**: 2.2× the instance-hours for this run. After the burst, 4 instances kept running (scale-in waits ~15 min
  below target) while serving only 4 req/s. Real-time with auto scaling still never goes below `MinCapacity`
  (here 1); scale to zero exists only for async (part 03).
- **P95 at 4 instances (1.7 s) is still above the 5-user level (1.2 s)**: 20 users need about 4-5 instances at the
  250 target, and `MaxCapacity=4` caps it. The max is also a cost guard.

Ways to react faster, not scripted here: a lower target (more headroom, more cost); step scaling with bigger steps;
scheduled scaling before known peaks; the high-resolution metric `ConcurrentRequestsPerModel` (10-second data
instead of 1 minute) for target tracking.

### 4. Errors in the logs

`logs_errors.py --send-bad 3` sends requests without `question`. The client gets `ModelError` (400) with the
message from `inference.py`; the full traceback is in CloudWatch Logs:

```
[i-0fb3594162d6e9b96]  [INFO ] W-model-2-stdout ... Traceback (most recent call last):
[i-0fb3594162d6e9b96]  [INFO ] W-model-2-stdout ...     raise ValueError(f"item {i}: question must not be empty")
[i-0fb3594162d6e9b96]  [INFO ] W-model-2-stdout ... ValueError: item 0: question must not be empty
[i-0fb3594162d6e9b96]  [INFO ] W-model-3-stdout ... mms.service.PredictionException: item 0: question must not be empty
```

- One log stream per instance (`i-0fb...`), so with 4 instances, Logs Insights is the easy way to search all of them.
- The model server writes Python errors at level `[INFO]`: filter on the text (`error|exception|traceback`), not on the
  log level.
- These count as `Invocation4XXErrors`. The Hugging Face container turns every exception into a 400, so
  `Invocation5XXErrors` stays at 0 even when the code crashes (also noted in part 02).

## Files written by the runs

`results/` holds the raw data of the runs above: `<label>_requests.csv` (one row per request),
`<label>_instances.csv`, `<label>_meta.json`, and the plots.
