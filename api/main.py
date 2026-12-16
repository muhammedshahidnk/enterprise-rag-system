
import logging
import time

from fastapi import FastAPI, HTTPException,Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from fastapi import FastAPI, HTTPException, Request

# from src.enterprise_rag.rag_system import answer_query
from enterprise_rag.rag_system import RagQueryService

from api.schemas import (
    QueryRequest,
    QueryResponse,
    HealthResponse
)

from contextlib import asynccontextmanager


# Logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)




@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Initializing RAG retrieval service...")

    # Load saved FAISS index, chunks, BM25 and Gemini
    app.state.rag = RagQueryService()

    print("RAG retrieval service initialized.")

    yield

    # Application shutdown
    app.state.rag = None

    print("RAG service shutdown.")


# Create FastAPI application
app = FastAPI(
    title="Enterprise RAG API",
    description="API for Enterprise Retrieval Augmented Generation",
    version="1.0.0",
    lifespan=lifespan
)



# Allow React frontend to communicate with FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# @app.get("/", response_model=HealthResponse)
# async def root():

#     return {
#         "status": "running",
#         "application": "Enterprise RAG API"
#     }


# @app.get("/health", response_model=HealthResponse)
# async def health_check():

#     return {
#         "status": "healthy",
#         "application": "Enterprise RAG API"
#     }


@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest, http_request: Request):
    start_time = time.perf_counter()
    rag_system = http_request.app.state.rag
    try:
        
        logger.info("Received query: %s", request.query)

        result = await run_in_threadpool(
            rag_system.answer_query,
            request.query,
            use_gemini_llm=True,
        )

        # Keep your existing result normalization and response code here.
        # Normalize the result from the existing RAG pipeline
        sources = []

        if isinstance(result, dict):

            answer = (
                result.get("answer")
                or result.get("response")
                or result.get("output")
            )

            sources = result.get("sources", []) or []

            if answer is None:
                answer = str(result)

        else:
            answer = str(result)

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(
            "Query completed in %.2f ms",
            latency_ms
        )

        return QueryResponse(
            answer=answer,
            sources=sources,
            latency_ms=round(latency_ms, 2)
        )

    except Exception as error:

        logger.exception("RAG query failed")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question."
        ) from error
