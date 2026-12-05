# 01 - Deploy a VQA model on a SageMaker real-time endpoint

In the FastAPI repo we wrote the web server, built the Docker image, and had to run it somewhere.
Here we only write the **model code**; SageMaker provides the server, the container, the machine,
HTTPS, logs and metrics.

## Self-managed vs managed serving

| | FastAPI + Docker (self-managed) | SageMaker endpoint (managed) |
|---|---|---|
| HTTP server, routing, validation | we write it (`app.py`) | provided (model server inside the container) |
| Docker image | we build and push it | prebuilt Hugging Face DLC (or our own) |
| Machines, OS patches, restarts | ours | SageMaker |
| Load model at startup | FastAPI `lifespan` | `model_fn()` |
| Request handling | route function | `input_fn()` → `predict_fn()` → `output_fn()` |
| Auth / HTTPS | ours | IAM (SigV4) + HTTPS by default |
| Logs / metrics | ours | CloudWatch, out of the box |
| Scaling | ours | instance count + auto scaling (part 04) |
| Cost | the server, always on | per instance-hour, always on (serverless/async in part 03 can scale to 0) |

## Deployment workflow

```
download_model.py      package_model.py              deploy_boto3.py
HF Hub ──▶ artifacts/vilt ──▶ model.tar.gz ──▶ S3 ──▶ Model ──▶ EndpointConfig ──▶ Endpoint ◀── invoke.py
            + code/inference.py                       (image +    (instance type,     (HTTPS,
                                                       S3 uri +    count)              InService)
                                                       role)
```

- **Model artifact**: `model.tar.gz` on S3 (weights + processor + `code/inference.py`).
- **SageMaker Model**: a pointer = container image + artifact + execution role. Nothing runs yet.
- **EndpointConfig**: which Model(s), on which instance type, how many instances.
- **Endpoint**: the running service. Updating an endpoint = pointing it to a new EndpointConfig (part 02).

## The inference container and our 4 hooks

We use the prebuilt **Hugging Face PyTorch inference container** (transformers 4.51.3, PyTorch 2.6, Python 3.12).
At startup it extracts `model.tar.gz` to `/opt/ml/model`, imports `code/inference.py`, and wires our functions
into its model server:

| Hook | Called | ViLT version |
|---|---|---|
| `model_fn(model_dir)` | once per worker | load `ViltProcessor` + `ViltForQuestionAnswering` from `/opt/ml/model` |
| `input_fn(body, content_type)` | per request | JSON → PIL images + questions; validation errors → 4xx |
| `predict_fn(data, model)` | per request | one forward pass for the whole list, argmax → answer + score |
| `output_fn(prediction, accept)` | per request | dict → JSON string (body only, see Notes) |

Request and response (one item, or a list of up to 32 items for a batch):

```json
{"image": "<base64 jpg/png>", "question": "How many cats are there?"}
{"answer": "2", "score": 0.9461, "latency_ms": 101.3, "model": "v1-vilt"}
```

`model` was added in part 02, to see which version answered during a blue/green deployment.

Images travel as base64 inside JSON (the FastAPI version used multipart upload). `invoke_endpoint`
accepts payloads up to 25 MB for real-time inference: plenty for photos.

## Run

From the project root, with the venv active:

```bash
python 01-deploy-endpoint/download_model.py       # ~470 MB into artifacts/vilt
python 01-deploy-endpoint/test_handlers_local.py  # run the 4 hooks locally first
python 01-deploy-endpoint/package_model.py        # model.tar.gz -> s3://.../vqa/models/vilt/v1/
python 01-deploy-endpoint/deploy_boto3.py         # ~5-10 min, endpoint vqa-vilt-rt
python 01-deploy-endpoint/invoke.py               # send requests
python cleanup.py                                 # stop paying
```

## Connect the endpoint to FastAPI: `gateway/`

Apps and the existing `client.py` speak the FastAPI repo's API (`POST /v1/vqa/predict`, multipart upload).
We keep that contract with a thin FastAPI **gateway** that forwards each request to the endpoint:

```
Before:  Client ──multipart──▶ FastAPI (ViLT loaded in lifespan, torch, 2+ GB image)
After :  Client ──multipart──▶ FastAPI gateway ──boto3 invoke_endpoint (JSON, base64)──▶ SageMaker endpoint
                                (validation, API contract,                              (model serving,
                                 error mapping, no torch)                                scaling, logs)
```

| Gateway does | SageMaker endpoint does |
|---|---|
| Keep the public API unchanged (multipart, `VQAResponse`) | Load and run the model |
| Cheap validation before paying for a call (blank question, not an image, too big) | Decode the image, run ViLT |
| Translate SageMaker errors to HTTP codes | Return 4xx from `inference.py` on bad input |
| Hold AWS credentials (clients never see them) | IAM auth on every call |

Error mapping in `gateway/app.py`:

| Situation | Gateway returns |
|---|---|
| Blank question / not an image / empty file | `400` (endpoint not called) |
| Image larger than 10 MB | `413` |
| `inference.py` raised a 4xx (`ModelError`, e.g. undecodable image) | `400` with the model's message |
| Endpoint missing (deleted) / throttling / not ready | `503` |
| Endpoint timeout | `504` |
| Other SageMaker error | `502` |

Run (endpoint `vqa-vilt-rt` must be InService):

```bash
cd 01-deploy-endpoint/gateway
uvicorn app:app --port 8000          # terminal 1
python test_gateway.py               # terminal 2: valid + invalid requests
```

Swagger UI at http://localhost:8000/docs: open `POST /v1/vqa/predict` → *Try it out* → choose an image,
type a question → *Execute*.

The **unchanged** client of the FastAPI repo also works, which is the point of the gateway:

```bash
cd ../../../vqa-deployment-in-production/01-basic-vqa-api
python client.py
```

Results (2026-12-05, gateway on a laptop in Vietnam, endpoint in us-east-1):

```
GET /health -> 200 {'status': 'ok', 'endpoint': 'vqa-vilt-rt', 'endpoint_status': 'InService'}
How many cats are there?     -> 200 {'answer': '2', 'score': 0.9444, 'latency_ms': 444.9, 'endpoint_latency_ms': 2225.0}
What room is this?           -> 200 {'answer': 'dining room', 'score': 0.5902, 'latency_ms': 458.9, 'endpoint_latency_ms': 1011.5}
Is there a bed?              -> 200 {'answer': 'yes', 'score': 1.0, 'latency_ms': 409.0, 'endpoint_latency_ms': 964.1}
blank question              -> 400 question must not be empty                     (endpoint not called)
text file as text/plain     -> 400 file must be an image                          (endpoint not called)
text file sent as image/png -> 400 could not decode image (expected base64 ...)   (error from inference.py)
endpoint deleted            -> 503 SageMaker endpoint vqa-vilt-rt not found (deleted or not deployed)
original client.py          -> 200 {'answer': '2', 'score': 0.9444, ...}
```

`endpoint_latency_ms - latency_ms` (~500 ms) is the network to us-east-1 plus SageMaker overhead; the first
call also pays TLS setup. A gateway deployed in the same region would cut most of it.

Docker (credentials mounted read-only from the host, never copied into the image):

```bash
docker build -t vqa-gateway 01-deploy-endpoint/gateway
docker run --rm -p 8000:8000 -v ~/.aws:/root/.aws:ro vqa-gateway
```

In production the gateway would run on ECS / App Runner / Lambda with an IAM role allowed only
`sagemaker:InvokeEndpoint` on this endpoint.

## Deploy with the SageMaker SDK

`deploy_sdk.py` does the same deployment in one call with `HuggingFaceModel(...).deploy()`, to compare with the
explicit boto3 version. It creates a second endpoint (`vqa-vilt-sdk`), so run `cleanup.py` afterwards.

## Results (ml.m5.xlarge, us-east-1, client in Vietnam, 2026-11-15)

```
image                    question                     answer          score  model ms  client ms
coco_000000039769.jpg    How many cats are there?     2                0.94     448.4     2151.0   <- 1st call: TLS setup
coco_000000039769.jpg    What is the cat lying on?    bed              0.68     457.6      993.0
coco_000000000139.jpg    What room is this?           dining room      0.59     481.2     1049.1
coco_000000000632.jpg    Is there a bed?              yes              1.00     405.0     1051.9
batch of 4: model 1623.6 ms, client 2334.1 ms
invalid image: ModelError, OriginalStatusCode=400
```

- Endpoint creation took **3.6 minutes**.
- `client ms - model ms` (~550 ms) is mostly the network round trip Vietnam ↔ us-east-1 plus uploading the
  base64 image. From an app running in the same region it would be a few tens of ms.
- The same request takes ~160 ms on a laptop CPU but ~450 ms on `ml.m5.xlarge` (4 vCPU = 2 physical cores,
  4 model-server workers competing for them). Part 04 tunes workers / threads / instance type.
- A batch of 4 is not faster than 4 single calls on this CPU: batching pays off on GPU (part 04).

## Notes

- **`output_fn` returns only the body string** in the Hugging Face container. The generic SageMaker toolkit
  expects `(body, content_type)`; returning that tuple here makes the client receive
  `["{...}", "application/json"]`. `test_handlers_local.py` now checks this.
- **SDK deploy without `entry_point`** sets `SAGEMAKER_PROGRAM=""`, and the container then silently uses its
  default pipeline instead of our `inference.py` (error: `You need to provide a dictionary with keys
  {question:..., context:...}`). `deploy_sdk.py` therefore passes `env={"SAGEMAKER_PROGRAM": "inference.py"}`.
- **Hugging Face token:** ViLT is public, so `download_model.py` uses `token=False`; an expired token cached
  on the machine would otherwise cause a `401`.
- **Test locally first.** A typo in `inference.py` is only discovered when the endpoint fails to start,
  ~10 minutes later. `test_handlers_local.py` finds it in seconds.
- **Where are the logs?** CloudWatch log group `/aws/sagemaker/Endpoints/vqa-vilt-rt`.
- **Errors**: any exception in the hooks is returned as an error; `invoke_endpoint` raises `ModelError`
  with the original status code and message.
- **Workers**: the model server starts one worker per vCPU (4 on `ml.m5.xlarge`), each with its own copy of
  the model. Tuning this is part of part 04.
