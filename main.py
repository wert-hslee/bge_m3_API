"""
FastAPI application for serving BGE-M3 embedding model.

This application provides a REST API endpoint for generating embeddings
using the BAAI/bge-m3 model from HuggingFace.
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from FlagEmbedding import BGEM3FlagModel
from pydantic import BaseModel, Field, validator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global model instance
model: Optional[BGEM3FlagModel] = None

# Configuration
MODEL_NAME = "BAAI/bge-m3"
MAX_INPUT_LENGTH = 8192  # BGE-M3 supports up to 8192 tokens
EMBEDDING_DIMENSION = 1024  # BGE-M3 outputs 1024-dimensional embeddings


class EmbeddingRequest(BaseModel):
    """Request model for embedding generation."""

    sentence: str = Field(
        ...,
        description="Input text to generate embeddings for",
        min_length=1,
        max_length=100000  # Reasonable character limit
    )

    @validator('sentence')
    def validate_sentence(cls, v):
        """Validate that the sentence is not empty or just whitespace."""
        if not v or not v.strip():
            raise ValueError("Sentence cannot be empty or only whitespace")
        return v.strip()


class EmbeddingResponse(BaseModel):
    """Response model for embedding generation."""

    embedding: List[float] = Field(
        ...,
        description="Dense embedding vector"
    )
    dimension: int = Field(
        ...,
        description="Dimension of the embedding vector"
    )
    model: str = Field(
        ...,
        description="Model used for embedding generation"
    )
    processing_time_ms: float = Field(
        ...,
        description="Time taken to process the request in milliseconds"
    )


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str
    model_loaded: bool
    model_name: str
    device: str
    embedding_dimension: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for the FastAPI application.
    Handles model loading at startup and cleanup at shutdown.
    """
    global model

    logger.info("Starting application...")

    try:
        # Detect device (GPU if available, otherwise CPU)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")

        if device == "cuda":
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

        # Load BGE-M3 model
        logger.info(f"Loading model: {MODEL_NAME}")
        start_time = time.time()

        model = BGEM3FlagModel(
            MODEL_NAME,
            use_fp16=device == "cuda"  # Use FP16 on GPU for faster inference
        )

        load_time = time.time() - start_time
        logger.info(f"Model loaded successfully in {load_time:.2f} seconds")

        yield

    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")
        raise
    finally:
        # Cleanup
        logger.info("Shutting down application...")
        model = None


# Initialize FastAPI app with lifespan
app = FastAPI(
    title="BGE-M3 Embedding API",
    description="Production-ready API for generating embeddings using BGE-M3 model",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests."""
    start_time = time.time()

    logger.info(f"Incoming request: {request.method} {request.url.path}")

    response = await call_next(request)

    process_time = time.time() - start_time
    logger.info(
        f"Request completed: {request.method} {request.url.path} "
        f"Status: {response.status_code} Time: {process_time:.3f}s"
    )

    return response


@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information."""
    return {
        "name": "BGE-M3 Embedding API",
        "version": "1.0.0",
        "model": MODEL_NAME,
        "endpoints": {
            "embed": "/embed",
            "health": "/health",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint to verify the service is running
    and the model is loaded.
    """
    global model

    device = "cuda" if torch.cuda.is_available() else "cpu"

    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        model_name=MODEL_NAME,
        device=device,
        embedding_dimension=EMBEDDING_DIMENSION
    )


@app.post("/embed", response_model=EmbeddingResponse)
async def generate_embedding(request: EmbeddingRequest):
    """
    Generate embedding for the provided text using BGE-M3 model.

    Args:
        request: EmbeddingRequest containing the input sentence

    Returns:
        EmbeddingResponse with the generated embedding vector

    Raises:
        HTTPException: If model is not loaded or processing fails
    """
    global model

    if model is None:
        logger.error("Model not loaded")
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Service is starting up or encountered an error."
        )

    try:
        start_time = time.time()

        # Generate embedding using dense encoding
        # BGE-M3 supports multiple types: dense, sparse, and colbert
        # For this API, we'll use dense embeddings
        logger.info(f"Generating embedding for text of length: {len(request.sentence)}")

        embeddings = model.encode(
            [request.sentence],  # Model expects a list of sentences
            batch_size=1,
            max_length=MAX_INPUT_LENGTH
        )

        # Extract the dense embedding (first element since we only sent one sentence)
        dense_embedding = embeddings['dense_vecs'][0].tolist()

        processing_time = (time.time() - start_time) * 1000  # Convert to milliseconds

        logger.info(f"Embedding generated successfully in {processing_time:.2f}ms")

        return EmbeddingResponse(
            embedding=dense_embedding,
            dimension=len(dense_embedding),
            model=MODEL_NAME,
            processing_time_ms=round(processing_time, 2)
        )

    except Exception as e:
        logger.error(f"Error generating embedding: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error generating embedding: {str(e)}"
        )


@app.post("/embedding", response_model=EmbeddingResponse)
async def generate_embedding_alias(request: EmbeddingRequest):
    """
    Alternative endpoint for embedding generation (alias for /embed).
    """
    return await generate_embedding(request)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Handle validation errors."""
    logger.warning(f"Validation error: {str(exc)}")
    return JSONResponse(
        status_code=422,
        content={"detail": str(exc)}
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        log_level="info",
        reload=False  # Set to True for development
    )
