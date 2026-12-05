from pydantic import BaseModel


class VQAResponse(BaseModel):
    # Same three fields as the FastAPI repo, so existing clients keep working.
    answer: str
    score: float
    latency_ms: float           # model forward pass, measured inside the endpoint
    # New: where the answer came from and how long the SageMaker call took from the gateway.
    endpoint: str
    endpoint_latency_ms: float  # invoke_endpoint round trip (network + SageMaker overhead + model)
