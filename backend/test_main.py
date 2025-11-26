"""
Minimal test endpoint to verify Modal deployment works without Gemini.
"""

from fastapi import FastAPI, Form
from typing import Optional
import json
import base64

test_app = FastAPI()

@test_app.get("/")
def health():
    return {"status": "ok", "message": "MemoryLens backend running (Gemini-free)"}

@test_app.post("/test")
async def test_endpoint(query: str = Form(...)):
    """Simple test endpoint that doesn't use any AI"""
    return {
        "text_response": f"You said: {query}",
        "audio_response": None,
        "status": "working"
    }

@test_app.post("/chat")
async def chat_simple(query: str = Form(...)):
    """Ultra-simple chat that returns canned responses"""
    
    query_lower = query.lower()
    
    if "hello" in query_lower or "hi" in query_lower:
        response = "Hello! I'm MemoryLens, your memory assistant."
    elif "help" in query_lower:
        response = "I can help you remember people, places, and things. Upload an image and ask me about it!"
    else:
        response = f"I heard you say: {query}. The system is working!"
    
    return {
        "text_response": response,
        "audio_response": None,
        "reasoning_steps": []
    }
