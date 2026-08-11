from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from inference import generate_story

app = FastAPI(title="SLM Children's Stories API")

# Allow the web page (served separately or from disk) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    prompt: str = Field(default="Once upon a time,", max_length=300)
    max_new_tokens: int = Field(default=100, ge=1, le=300)
    temperature: float = Field(default=0.8, ge=0.1, le=2.0)
    top_k: int = Field(default=50, ge=1, le=200)


class GenerateResponse(BaseModel):
    story: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    story = generate_story(
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
    )
    return GenerateResponse(story=story)


# Serve the web UI (static/index.html) at the root
app.mount("/", StaticFiles(directory="static", html=True), name="static")
