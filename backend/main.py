import os
import logging
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

import utils.logger
from api.routes import document as document_router
from api.routes import chat as chat_router
from api.routes import llm as llm_router
from api.routes import embeddings as embeddings_router

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(document_router.router)
app.include_router(chat_router.router)
app.include_router(llm_router.router)
app.include_router(embeddings_router.router)


@app.get("/")
def read_root():
    return {"message": "Server is running."}


if __name__ == "__main__":
    host = os.getenv("APP_HOST", "127.0.0.1")
    port = int(os.getenv("APP_PORT", 8005))

    logging.info(f"Starting server on {host}:{port}")
    uvicorn.run("main:app", host=host, port=port, reload=True)
