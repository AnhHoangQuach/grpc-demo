from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import (
    APIError,
    APITimeoutError,
    RateLimitError
)

from app.schemas import ChatRequest, ChatResponse
from app.services.ai_service import generate_answer
from app.services.streaming_service import stream_answer


app = FastAPI(
    title="Minimal AI Service",
    description="E-commerce AI Customer Support",
    version="1.0.0"
)


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):

    return StreamingResponse(
        stream_answer(request.question),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


@app.get("/health")
def health_check():
    return {
        "status": "UP"
    }


@app.post(
    "/api/chat",
    response_model=ChatResponse
)
def chat(request: ChatRequest):

    try:
        return generate_answer(request.question)

    except RateLimitError:
        raise HTTPException(
            status_code=429,
            detail="AI provider rate limit exceeded"
        )

    except APITimeoutError:
        raise HTTPException(
            status_code=504,
            detail="AI provider timeout"
        )

    except APIError:
        raise HTTPException(
            status_code=502,
            detail="AI provider error"
        )
