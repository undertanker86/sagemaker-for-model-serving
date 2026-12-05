FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py schemas.py ./

# The image is ~150 MB instead of several GB: no model, no torch.
# AWS credentials come from the host at run time (see README), never baked into the image.
ENV SAGEMAKER_ENDPOINT=vqa-vilt-rt AWS_REGION=us-east-1
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
