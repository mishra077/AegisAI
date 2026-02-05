from fastapi import FastAPI, HTTPException
from celery import Celery
from pydantic import BaseModel
import uuid

app = FastAPI()

celery_app = Celery(
    "vanguard_task",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/0"
)

class ImageRequest(BaseModel):
    prompt:str

@app.post("/generate", status_code=202)
async def create_task(request:ImageRequest):
    # Send the prompt to RAG for verification and if flagged return the santized prompt
    safe_prompt = request.prompt # To be implemented

    task_id = str(uuid.uuid4())

    # Send this task to the redis queue
    # This request will be sent to the Razer Laptop for image generation
    celery_app.send_task(
        "worker.tasks.generate_image",
        args=[safe_prompt, task_id],
        task_id=task_id
    )

    return {
        "task_id": task_id,
        "original_prompt": request.prompt,
        "sanitized_prompt": safe_prompt,
        "status": "Accepted & Queued"
    }

@app.get("/status/{task_id}")
async def get_status(task_id:str):
    # Check if the image has been generated
    res = celery_app.AsyncResult(task_id)
    return {
        "task_id": task_id,
        "state": res.state,
        "result": res.result if res.ready() else None
    }
