import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows your GitHub Pages mobile app to connect
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)

UPSTOX_TOKEN = os.environ.get("UPSTOX_ACCESS_TOKEN", "")
# ... keep your existing snapshot & Upstox EMA-9/21, RSI-14, VWAP routes here ...
