import os
import base64
# import google.generativeai as genai  # DISABLED - Gemini API unreliable
from openai import OpenAI
import requests
import json
from PIL import Image
import io

# --- Vision Integration (prefers local Modal, falls back to Nebius) ---
def _get_nebius_client():
    # Prefer local OpenAI-compatible endpoint if provided
    base_url = os.environ.get("LOCAL_LLM_BASE_URL")
    api_key = os.environ.get("LOCAL_LLM_API_KEY")
    if not base_url:
        base_url = "https://api.studio.nebius.ai/v1/"
        api_key = api_key or os.environ.get("NEBIUS_API_KEY")

    if not api_key:
        print("Warning: Vision API key not set.")
        return None
    return OpenAI(
        base_url=base_url,
        api_key=api_key
    )

def generate_caption(image_bytes):
    """Generate image caption using Nebius Qwen-VL"""
    client = _get_nebius_client()
    if not client:
        return "Image captioning unavailable."
    
    try:
        # Encode image to base64
        base64_image = base64.b64encode(image_bytes).decode('utf-8')
        
        response = client.chat.completions.create(
            model="Qwen/Qwen2.5-VL-72B-Instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image in detail for a blind user."},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                        },
                    ],
                }
            ],
            max_tokens=512
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Nebius Vision Error: {e}")
        return "Could not generate caption."

def extract_text(image_bytes):
    """Extract text from image using Nebius Qwen-VL"""
    client = _get_nebius_client()
    if not client:
        return ""
    
    try:
        # Encode image to base64
        base64_image = base64.b64encode(image_bytes).decode('utf-8')
        
        response = client.chat.completions.create(
            model="Qwen/Qwen2.5-VL-72B-Instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract all visible text from this image. Return only the text."},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                        },
                    ],
                }
            ],
            max_tokens=1024
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Nebius OCR Error: {e}")
        return ""

# --- OpenAI Integration (COMMENTED OUT - Using Gemini instead) ---
# def _get_openai_client():
#     api_key = os.environ.get("OPENAI_API_KEY")
#     if not api_key:
#         print("Warning: OPENAI_API_KEY not set.")
#         return None
#     return OpenAI(api_key=api_key)

def get_metadata(caption, user_text, extracted_text):
    """Extract structured metadata - FALLBACK VERSION"""
    # Simple rule-based metadata extraction
    metadata = {
        "type": "other",
        "description": f"{caption}. {user_text}",
        "tags": []
    }
    
    # Detect type from user text
    user_lower = user_text.lower()
    if any(word in user_lower for word in ["person", "friend", "colleague", "family"]):
        metadata["type"] = "person"
        # Try to extract name
        words = user_text.split()
        for i, word in enumerate(words):
            if word.lower() in ["is", "named", "called"] and i + 1 < len(words):
                metadata["name"] = words[i + 1].strip(".,!?")
                break
    elif any(word in user_lower for word in ["place", "location", "building"]):
        metadata["type"] = "place"
    elif any(word in user_lower for word in ["document", "text", "note"]):
        metadata["type"] = "text"
    
    return metadata

def get_chat_response(query, context_memories):
    """Generate chat response using retrieved memories without external LLM."""
    if not context_memories:
        return "I don't have any relevant memories about that."

    lines = []
    for i, mem in enumerate(context_memories[:3]):
        md = mem.get("metadata", {})
        name = md.get("name") or md.get("type", "memory")
        desc = md.get("description", "No description.")
        loc = md.get("location")
        tags = md.get("tags") or []
        when = md.get("created_at")
        score = md.get("similarity_score")

        parts = [f"{name}: {desc}"]
        if loc:
            parts.append(f"location: {loc}")
        if tags:
            parts.append(f"tags: {', '.join(tags)}")
        if when:
            parts.append(f"when: {when}")
        if score is not None:
            parts.append(f"similarity: {score:.2f}")

        lines.append(f"Match {i+1}: " + "; ".join(parts))

    return "Here is what I found:\n" + "\n".join(lines)

# --- ElevenLabs Integration ---
def generate_audio(text):
    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        print("Warning: ELEVENLABS_API_KEY not set.")
        return None
        
    url = "https://api.elevenlabs.io/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM" # Default voice (Rachel)
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json"
    }
    payload = {
        "text": text,
        "model_id": "eleven_monolingual_v1",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.5}
    }
    
    try:
        response = requests.post(url, json=payload, headers=headers)
        response.raise_for_status()
        return response.content
    except Exception as e:
        print(f"ElevenLabs Error: {e}")
        return None
