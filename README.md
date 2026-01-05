# BGE-M3 Embedding API

Production-ready FastAPI application for serving the BGE-M3 (BAAI/bge-m3) embedding model as a containerized REST API service.

## Features

- **High-Performance Embeddings**: Generates 1024-dimensional dense embeddings using the state-of-the-art BGE-M3 model
- **Production-Ready**: Includes proper error handling, logging, health checks, and validation
- **Docker Containerized**: Easy deployment with Docker and Docker Compose
- **GPU Support**: Automatically detects and uses GPU if available, falls back to CPU
- **REST API**: Simple and intuitive POST endpoint for embedding generation
- **Auto Documentation**: Swagger UI and ReDoc available out of the box
- **Security**: Runs as non-root user in container with proper security practices
- **Optimized**: Multi-stage Docker build for smaller image size and faster startup

## Quick Start

### Using Docker Compose (Recommended)

```bash
# Clone or navigate to the project directory
cd bge_m3_api

# Build and start the service
docker-compose up -d

# Check service status
docker-compose ps

# View logs
docker-compose logs -f

# Test the API
curl -X POST "http://localhost:8000/embed" \
  -H "Content-Type: application/json" \
  -d '{"sentence": "This is a test sentence for embedding generation."}'

# Stop the service
docker-compose down
```

### Using Docker

```bash
# Build the Docker image
docker build -t bge-m3-api .

# Run the container
docker run -d \
  --name bge-m3-api \
  -p 8000:8000 \
  -v huggingface-cache:/app/.cache/huggingface \
  bge-m3-api

# Check logs
docker logs -f bge-m3-api

# Stop and remove container
docker stop bge-m3-api
docker rm bge-m3-api
```

### Local Development (Without Docker)

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the application
python main.py

# Or use uvicorn directly
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## API Endpoints

### 1. Generate Embedding

**Endpoint**: `POST /embed` or `POST /embedding`

**Request**:
```json
{
  "sentence": "Your input text here"
}
```

**Response**:
```json
{
  "embedding": [0.123, -0.456, 0.789, ...],
  "dimension": 1024,
  "model": "BAAI/bge-m3",
  "processing_time_ms": 45.67
}
```

**Example**:
```bash
curl -X POST "http://localhost:8000/embed" \
  -H "Content-Type: application/json" \
  -d '{"sentence": "Machine learning is transforming the world."}'
```

### 2. Health Check

**Endpoint**: `GET /health`

**Response**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "BAAI/bge-m3",
  "device": "cuda",
  "embedding_dimension": 1024
}
```

**Example**:
```bash
curl http://localhost:8000/health
```

### 3. Root Information

**Endpoint**: `GET /`

**Response**:
```json
{
  "name": "BGE-M3 Embedding API",
  "version": "1.0.0",
  "model": "BAAI/bge-m3",
  "endpoints": {
    "embed": "/embed",
    "health": "/health",
    "docs": "/docs"
  }
}
```

### 4. Interactive Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Configuration

### Environment Variables

- `PYTHONUNBUFFERED=1`: Ensures logs are displayed immediately
- `HF_HOME`: HuggingFace cache directory (default: `/app/.cache/huggingface`)
- `TRANSFORMERS_CACHE`: Transformers model cache directory

### Model Configuration

Edit `main.py` to customize:

```python
MODEL_NAME = "BAAI/bge-m3"           # Model identifier
MAX_INPUT_LENGTH = 8192               # Maximum token length
EMBEDDING_DIMENSION = 1024            # Output dimension
```

### Resource Limits

Adjust in `docker-compose.yml`:

```yaml
deploy:
  resources:
    limits:
      cpus: '4'
      memory: 8G
    reservations:
      cpus: '2'
      memory: 4G
```

## GPU Support

### Docker with GPU

1. Install [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

2. Update `docker-compose.yml`:

```yaml
services:
  bge-m3-api:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

3. Update `requirements.txt` for CUDA support:

```txt
# Replace torch lines with:
--extra-index-url https://download.pytorch.org/whl/cu118
torch==2.2.0+cu118
torchvision==0.17.0+cu118
torchaudio==2.2.0+cu118
```

4. Rebuild and run:

```bash
docker-compose up --build -d
```

## Performance Optimization

### Tips for Production

1. **Use GPU**: Significantly faster inference (10-50x speedup)
2. **Increase Workers**: For CPU, run multiple uvicorn workers
   ```bash
   uvicorn main:app --workers 4 --host 0.0.0.0 --port 8000
   ```
3. **Enable Batch Processing**: Modify the API to accept multiple sentences
4. **Use nginx**: Add reverse proxy for load balancing (see commented section in docker-compose.yml)
5. **Cache Results**: Implement Redis caching for repeated queries

### Benchmark

On typical hardware:
- **CPU (Intel i7)**: ~100-200ms per request
- **GPU (RTX 3090)**: ~10-20ms per request

Model loading time:
- **CPU**: ~10-30 seconds
- **GPU**: ~5-15 seconds

## Troubleshooting

### Model Download Issues

If model download fails:

```bash
# Pre-download the model
python -c "from FlagEmbedding import BGEM3FlagModel; BGEM3FlagModel('BAAI/bge-m3')"
```

### Out of Memory

Reduce batch size or use CPU mode:

```python
# In main.py
model = BGEM3FlagModel(MODEL_NAME, use_fp16=False)
```

### Port Already in Use

Change the port mapping in `docker-compose.yml`:

```yaml
ports:
  - "8080:8000"  # Map to port 8080 instead
```

## Testing

### Manual Testing

```bash
# Health check
curl http://localhost:8000/health

# Generate embedding
curl -X POST "http://localhost:8000/embed" \
  -H "Content-Type: application/json" \
  -d '{"sentence": "Test sentence"}'
```

### Python Client Example

```python
import requests
import json

url = "http://localhost:8000/embed"
data = {"sentence": "This is a test sentence."}

response = requests.post(url, json=data)
result = response.json()

print(f"Embedding dimension: {result['dimension']}")
print(f"Processing time: {result['processing_time_ms']}ms")
print(f"First 5 values: {result['embedding'][:5]}")
```

### Using httpx (Async)

```python
import asyncio
import httpx

async def get_embedding(text: str):
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://localhost:8000/embed",
            json={"sentence": text}
        )
        return response.json()

# Run
result = asyncio.run(get_embedding("Test sentence"))
print(result)
```

## Project Structure

```
bge_m3_api/
├── main.py              # FastAPI application
├── requirements.txt     # Python dependencies
├── Dockerfile          # Docker build configuration
├── docker-compose.yml  # Docker Compose configuration
├── .dockerignore       # Docker ignore rules
└── README.md          # This file
```

## Dependencies

### Core Libraries

- **FastAPI**: Modern web framework for building APIs
- **Uvicorn**: ASGI server for running FastAPI
- **FlagEmbedding**: BGE models library
- **PyTorch**: Deep learning framework
- **Transformers**: HuggingFace transformers library

See `requirements.txt` for complete list with pinned versions.

## Security Considerations

- Container runs as non-root user (UID 1000)
- No sensitive data in logs
- CORS configured (adjust for production)
- Input validation on all endpoints
- Health check endpoint for monitoring
- Resource limits to prevent DoS

## License

This project uses the BGE-M3 model from BAAI, which is licensed under MIT License.

## References

- [BGE-M3 Model](https://huggingface.co/BAAI/bge-m3)
- [FlagEmbedding GitHub](https://github.com/FlagOpen/FlagEmbedding)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)

## Support

For issues, questions, or contributions:
1. Check existing issues
2. Review the troubleshooting section
3. Check FastAPI and BGE-M3 documentation

## Changelog

### Version 1.0.0
- Initial release
- BGE-M3 model integration
- FastAPI REST API
- Docker containerization
- Health checks and logging
- Production-ready configuration
