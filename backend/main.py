import modal
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import json
import os
import base64

# Import our modules
# Note: In Modal, we need to ensure these are available in the image or mounted.
# For this structure, we assume they are in the same package/directory.
from backend import qdrant_store, ai_utils
from backend.reasoning_agent import ReasoningAgent
from backend.executor import ToolExecutor, parse_agent_output
from mcp_server.server import MCPServer

# Define the Modal image with necessary dependencies
image = (modal.Image.debian_slim()
    .pip_install(
        "fastapi",
        "uvicorn",
        "python-multipart",
        "openai",
        "google-generativeai",
        "elevenlabs",
        "requests",
        "numpy",
        "pillow",
        "transformers",
        "torch"
    )
    .add_local_python_source("backend")
    .add_local_python_source("mcp_server")
)

app = modal.App("memorylens-backend", image=image)

# FastAPI app for the web endpoint
web_app = FastAPI(title="MemoryLens API")

# Initialize helpers
# In a real Modal app, we might want to initialize these inside the function or use dependency injection
# For simplicity, we instantiate them here, but note that state doesn't persist across container restarts easily unless using Volumes.
# For MCP, we'll use a local file which is ephemeral in Modal unless mounted. 
# We will mount a volume for MCP storage.
volume = modal.Volume.from_name("memorylens-data", create_if_missing=True)

@web_app.get("/")
def health_check():
    return {"status": "ok", "message": "MemoryLens Backend is running"}

# Initialize CLIP model globally for reuse
# In a real Modal app, this should be loaded inside the container image build or cached
try:
    from transformers import CLIPProcessor, CLIPModel
    import torch
    
    print("Loading CLIP model...")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    print("CLIP model loaded.")
except Exception as e:
    print(f"Error loading CLIP model: {e}")
    clip_model = None
    clip_processor = None

def get_local_image_embedding(image_bytes):
    if not clip_model or not clip_processor:
        print("CLIP model not available.")
        return [0.0] * 512
        
    try:
        from PIL import Image
        import io
        image = Image.open(io.BytesIO(image_bytes))
        inputs = clip_processor(images=image, return_tensors="pt")
        
        with torch.no_grad():
            image_features = clip_model.get_image_features(**inputs)
            
        # Normalize
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        return image_features[0].tolist()
    except Exception as e:
        print(f"Error generating local image embedding: {e}")
        return [0.0] * 512

def get_local_text_embedding(text):
    if not clip_model or not clip_processor:
        print("CLIP model not available.")
        return [0.0] * 512
        
    try:
        inputs = clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True)
        
        with torch.no_grad():
            text_features = clip_model.get_text_features(**inputs)
            
        # Normalize
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        return text_features[0].tolist()
    except Exception as e:
        print(f"Error generating local text embedding: {e}")
        return [0.0] * 512


def _sanitize_for_json(obj):
    """
    Recursively convert tool outputs to JSON-safe values.
    Encodes bytes as base64 strings to avoid FastAPI serialization errors.
    """
    if isinstance(obj, bytes):
        return base64.b64encode(obj).decode("utf-8")
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(item) for item in obj]
    return obj


def _looks_like_uuid(value: object) -> bool:
    """Lightweight check to see if a string resembles a UUID."""
    if not isinstance(value, str):
        return False
    parts = value.split("-")
    return len(parts) == 5 and all(parts)


def _fallback_plan(has_image: bool):
    """Plan to run when the agent returns invalid JSON."""
    if has_image:
        return {
            "plan": [
                {"action": "IMAGE_EMBED", "params": {"image": "user_image"}},
                {"action": "MEMORY_SEARCH", "params": {"embedding": "$IMAGE_EMBED.output", "type": "image", "limit": 5}},
            ]
        }
    else:
        return {
            "plan": [
                {"action": "TEXT_EMBED", "params": {"text": ""}},  # text gets filled at runtime
            {"action": "MEMORY_SEARCH", "params": {"embedding": "$TEXT_EMBED.output", "type": "text", "limit": 5}},
        ]
    }


def _filter_search_results(results, is_image: bool):
    """
    Apply similarity thresholds to search results.
    Image queries use a higher bar to avoid mismatches.
    """
    if not results:
        return [], 0.0

    image_threshold = 0.98
    text_threshold = 0.30
    threshold = image_threshold if is_image else text_threshold

    filtered = []
    for res in results:
        score = res.get("score", 0.0)
        if not -1.0 <= score <= 1.0:
            print(f"Warning: Invalid similarity score {score} for result {res.get('id')}. Skipping.")
            continue
            
        # If we have modality-specific scores, blend them (cross-encoder stand-in)
        md = res.get("metadata") or res.get("payload", {}).get("metadata", {}) or {}
        img_score = md.get("image_score")
        txt_score = md.get("text_score")
        if img_score is not None or txt_score is not None:
            img = img_score if img_score is not None else 0.0
            txt = txt_score if txt_score is not None else 0.0
            score = 0.7 * img + 0.3 * txt
        if score < threshold:
            continue
        payload = res.get("payload", {})
        md = md or payload.get("metadata", {}) or {}
        md["similarity_score"] = score
        md["text"] = payload.get("text", "")
        filtered.append({"metadata": md})

    # Recompute top_score with blended scores if available
    if filtered:
        top_score = max(item["metadata"].get("similarity_score", 0.0) for item in filtered)
    else:
        # Fallback to raw top score from original list
        top_score = results[0].get("score", 0.0) if results else 0.0

    return filtered, top_score

# ============================================================================
# NEW UNIFIED CHAT ENDPOINT (Reasoning Agent Architecture)
# ============================================================================

from fastapi import Header

# ... (other imports)

@web_app.post("/chat")
async def chat(
    query: str = Form(...),
    image: Optional[UploadFile] = File(None),
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """
    Unified chat endpoint using reasoning agent architecture.
    
    Accepts:
    - query: User's text input
    - image: Optional image upload
    - x_user_id: Optional user ID from header
    
    Returns:
    - text_response: Final answer
    - audio_response: Base64 encoded audio
    - reasoning_steps: (optional) Tool execution steps for debugging
    """
    user_id = x_user_id or "default-user"
    print(f"Chat request for user {user_id}: {query}, has_image: {image is not None}")
    
    # Read image if provided
    image_bytes = None
    if image:
        image_bytes = await image.read()
    
    # Initialize agent and executor
    agent = ReasoningAgent()
    executor = ToolExecutor(user_id=user_id)
    
    try:
        # Step 1: Agent generates initial plan
        agent_output = agent.reason(query, has_image=(image_bytes is not None))
        print(f"Agent output: {agent_output[:200]}...")
        
        # Step 2: Parse agent output
        try:
            plan_json = parse_agent_output(agent_output)
        except Exception as parse_err:
            print(f"Agent output parse error: {parse_err}")
            # Build fallback plan
            plan_json = _fallback_plan(has_image=(image_bytes is not None))
            # Inject the text if needed
            if not image_bytes:
                plan_json["plan"][0]["params"]["text"] = query
        
        # Step 3: Execute plan
        execution_result = executor.execute_plan(plan_json, user_image=image_bytes)
        
        # Step 4: Check if we need a second agent pass
        if execution_result.get("success") and "results" in execution_result:
            # Multi-step plan was executed, check if we got search results
            last_step = execution_result["results"][-1]
            
            if last_step.get("action") == "MEMORY_SEARCH" and last_step.get("success"):
                # We have search results, filter them and only ask agent if we have matches
                raw_results = last_step["result"]
                filtered_matches, top_score = _filter_search_results(raw_results, is_image=(image_bytes is not None))
                if not filtered_matches:
                    execution_result = {
                        "success": True,
                        "final": f"I couldn't find any matching memories (top similarity {top_score:.2f}).",
                        "tts": f"I couldn't find any matching memories (top similarity {top_score:.2f}).",
                        "results": execution_result.get("results", [])
                    }
                else:
                    # Build a lightweight result list with metadata only for the agent
                    slim_results = []
                    for fm in filtered_matches:
                        slim_results.append({"payload": {"metadata": fm.get("metadata", {})}})

                    final_output = agent.reason_with_results(query, slim_results)
                    final_json = parse_agent_output(final_output)
                    
                    # Execute final step (usually just TTS)
                    if "plan" in final_json:
                        final_execution = executor.execute_plan(final_json, user_image=image_bytes)
                        execution_result = final_execution
                    elif "final" in final_json:
                        execution_result = {"success": True, **final_json}
        
        # Step 5: Extract final response
        if execution_result.get("final"):
            # Direct final answer
            text_response = execution_result["final"]
            tts_text = execution_result.get("tts", text_response)
        elif execution_result.get("result"):
            # Single tool result
            last_result = execution_result["result"]
            # Avoid returning raw embeddings
            if isinstance(last_result, list) and len(last_result) > 10 and isinstance(last_result[0], (int, float)):
                text_response = "I processed the data but couldn't find a specific answer."
            else:
                text_response = str(last_result)
            tts_text = text_response
        elif execution_result.get("results"):
            # Multi-step results - get last successful result
            last_result = None
            save_success = any(
                step.get("success") and step.get("action") == "SAVE_MEMORY"
                for step in execution_result["results"]
            )

            # If we have a MEMORY_SEARCH result, synthesize an answer from matches
            search_answer = None
            for step in reversed(execution_result["results"]):
                if step.get("success") and step.get("action") == "MEMORY_SEARCH":
                    results = step.get("result") or []
                    matches, top_score = _filter_search_results(results, is_image=(image_bytes is not None))
                    if matches:
                        search_answer = ai_utils.get_chat_response(query, matches)
                    else:
                        search_answer = f"I couldn't find any matching memories (top similarity {top_score:.2f})."
                    break

            # Prefer non-TTS, non-bytes results for the textual response
            for step in reversed(execution_result["results"]):
                if not step.get("success"):
                    continue
                if step.get("action") == "TTS":
                    continue
                candidate = step.get("result")
                if isinstance(candidate, bytes):
                    continue
                last_result = candidate
                break

            # Fallback to any successful result if none matched the above filters
            if last_result is None:
                for step in reversed(execution_result["results"]):
                    if step.get("success"):
                        last_result = step.get("result")
                        break
            
            # If we successfully saved a memory but only have an id/none as a result, surface a friendly message
            if save_success and (last_result is None or _looks_like_uuid(last_result)):
                text_response = "Memory saved."
            elif search_answer:
                text_response = search_answer
            else:
                text_response = str(last_result) if last_result is not None else "Task completed"
            
            # Check if text_response looks like a vector (list of floats)
            # This prevents printing raw embeddings and sending them to TTS
            if isinstance(last_result, list) and len(last_result) > 10 and isinstance(last_result[0], (int, float)):
                text_response = "I processed the data but couldn't find a specific answer."
                
            tts_text = text_response
        else:
            text_response = "I couldn't process your request."
            tts_text = text_response
        
        # Generate audio if not already generated
        audio_b64 = None
        if "TTS" not in str(execution_result):
            # TTS wasn't called in plan, generate it now
            audio_bytes = ai_utils.generate_audio(tts_text)
            if audio_bytes:
                audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')
        else:
            # Extract audio from TTS tool result
            for step in execution_result.get("results", []):
                if step.get("action") == "TTS" and step.get("success"):
                    audio_bytes = step["result"]
                    if audio_bytes:
                        audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')
                    break
        
        reasoning_steps = _sanitize_for_json(execution_result.get("results", []))

        return {
            "text_response": text_response,
            "audio_response": audio_b64,
            "reasoning_steps": reasoning_steps
        }
    
    except Exception as e:
        print(f"Chat error: {e}")
        import traceback
        traceback.print_exc()
        
        error_msg = "I encountered an error processing your request. Please try again."
        audio_bytes = ai_utils.generate_audio(error_msg)
        audio_b64 = base64.b64encode(audio_bytes).decode('utf-8') if audio_bytes else None
        
        return {
            "text_response": error_msg,
            "audio_response": audio_b64,
            "error": str(e)
        }

# ============================================================================
# LEGACY ENDPOINTS (Keep for backward compatibility)
# ============================================================================

@web_app.post("/memories/image")
async def capture_memory(
    image: UploadFile = File(...),
    user_audio: Optional[UploadFile] = File(None),
    user_text: Optional[str] = Form(None),
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """Capture a memory with an image, optional audio/text, and user ID."""
    user_id = x_user_id or "default-user"
    print(f"Processing Capture Memory request for user {user_id}...")
    image_bytes = await image.read()
    
    # 1. Gemini: Caption + OCR
    caption = ai_utils.generate_caption(image_bytes)
    extracted_text = ai_utils.extract_text(image_bytes)
    print(f"Caption: {caption}")
    
    # 2. Modal (Local): Image Embedding (CLIP)
    image_embedding = get_local_image_embedding(image_bytes)
    
    # 3. OpenAI: Metadata
    user_input = user_text if user_text else "No user description provided."
    metadata = ai_utils.get_metadata(caption, user_input, extracted_text)
    print(f"Metadata: {metadata}")
    
    # 4. Local CLIP: Text Embedding
    # Combine all text sources for a rich semantic embedding
    full_text = f"{caption}. {user_input}. {extracted_text}"
    text_embedding = get_local_text_embedding(full_text)
    
    # 5. SQLite: Store Memory
    store = sqlite_store.SQLiteVectorStore()
    
    memory_data = {
        "text": full_text,
        "image_embedding": image_embedding,
        "text_embedding": text_embedding,
        "metadata": metadata
    }
    
    memory_id = store.store_memory(memory_data, user_id=user_id)
    
    # 6. MCP: Save Contact/Note if needed
    mcp = MCPServer(storage_file="/data/mcp_storage.json")
    if metadata.get("type") == "person" and metadata.get("name"):
        mcp.save_contact(metadata["name"], metadata.get("description", ""), metadata.get("tags", []))
    elif metadata.get("type") == "text" or "password" in full_text.lower():
        mcp.save_note(f"Note from {metadata.get('location', 'unknown')}", full_text)
        
    # 7. ElevenLabs: Confirmation
    response_text = f"Got it. I saved this as {metadata.get('name', 'a new memory')}."
    audio_bytes = ai_utils.generate_audio(response_text)
    audio_b64 = base64.b64encode(audio_bytes).decode('utf-8') if audio_bytes else None
    
    return {
        "memory_id": memory_id,
        "summary": response_text,
        "audio_response": audio_b64,
        "metadata": metadata
    }

@web_app.post("/memories/identify")
async def identify_person(
    image: UploadFile = File(...),
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """Identify a person from an image for a specific user."""
    user_id = x_user_id or "default-user"
    print(f"Processing Identify request for user {user_id}...")
    image_bytes = await image.read()
    
    # 1. Modal (Local): Image Embedding (CLIP)
    image_embedding = get_local_image_embedding(image_bytes)
    if not image_embedding or sum(abs(x) for x in image_embedding) == 0:
        return {
            "match_found": False,
            "text_response": "I couldn't process the image for matching.",
            "audio_response": None
        }
    
    # 2. Generate a fresh caption to power hybrid text search
    query_caption = ai_utils.generate_caption(image_bytes)
    caption_embedding = get_local_text_embedding(query_caption)
    
    # 3. SQLite: Search Image Collection
    store = sqlite_store.SQLiteVectorStore()
    image_results = store.search_memory(image_embedding, user_id=user_id, collection_type="image", limit=8)
    text_results = store.search_memory(caption_embedding, user_id=user_id, collection_type="text", limit=8)
    print(f"Found {len(image_results)} image matches and {len(text_results)} text matches for user {user_id}")
    
    # Hybrid combine: keep best of image/text scores
    combined = {}
    for res in image_results:
        rid = res.get("id")
        if not rid:
            continue
        entry = combined.setdefault(rid, {"image_score": 0.0, "text_score": 0.0, "metadata": {}})
        entry["image_score"] = res.get("score", 0.0)
        payload = res.get("payload", {})
        entry["metadata"] = payload.get("metadata", {})
    for res in text_results:
        rid = res.get("id")
        if not rid:
            continue
        entry = combined.setdefault(rid, {"image_score": 0.0, "text_score": 0.0, "metadata": {}})
        entry["text_score"] = res.get("score", 0.0)
        payload = res.get("payload", {})
        # Only set metadata if empty to prefer richer image metadata
        if not entry["metadata"]:
            entry["metadata"] = payload.get("metadata", {})
    
    hybrid_results = []
    for rid, entry in combined.items():
        # Combined score favors image match with some text influence
        score = 0.7 * entry["image_score"] + 0.3 * entry["text_score"]
        entry_md = entry.get("metadata", {})
        entry_md["similarity_score"] = score
        entry_md["image_score"] = entry["image_score"]
        entry_md["text_score"] = entry["text_score"]
        hybrid_results.append({"id": rid, "score": score, "metadata": entry_md})
    
    # Filter by high similarity threshold to avoid spurious matches
    filtered_matches, top_score = _filter_search_results(hybrid_results, is_image=True)
    
    if not filtered_matches:
        answer = f"I don't recognize this person or object (top similarity {top_score:.2f})."
    else:
        matches = [{"metadata": r["metadata"]} for r in filtered_matches]
        top_md = filtered_matches[0]["metadata"]
        answer = ai_utils.get_chat_response("Who is in this picture?", matches)
        answer += f"\nTop similarity {top_md.get('similarity_score',0):.2f} (image {top_md.get('image_score',0):.2f}, text {top_md.get('text_score',0):.2f})."
        
    audio_bytes = ai_utils.generate_audio(answer)
    audio_b64 = base64.b64encode(audio_bytes).decode('utf-8') if audio_bytes else None
    
    return {
        "match_found": bool(matches),
        "text_response": answer,
        "audio_response": audio_b64
    }

@web_app.post("/memories/query")
async def query_memory(
    query: str = Form(...),
    x_user_id: Optional[str] = Header(None, alias="X-User-Id")
):
    """Query memories for a specific user."""
    user_id = x_user_id or "default-user"
    print(f"Processing Query for user {user_id}: {query}")
    
    # 1. Local CLIP: Text Embedding
    text_embedding = get_local_text_embedding(query)
    
    # 2. SQLite: Search Text Collection
    store = sqlite_store.SQLiteVectorStore()
    results = store.search_memory(text_embedding, user_id=user_id, collection_type="text", limit=5)
    
    # Filter by similarity and enrich context
    SIMILARITY_THRESHOLD = 0.30
    matches = []
    for res in results:
        payload = res.get("payload", {})
        score = res.get("score", 0.0)
        if score < SIMILARITY_THRESHOLD:
            continue
        md = payload.get("metadata", {})
        md["similarity_score"] = score
        md["text"] = payload.get("text", "")
        matches.append({"metadata": md})
        
    answer = ai_utils.get_chat_response(query, matches)
    
    audio_bytes = ai_utils.generate_audio(answer)
    audio_b64 = base64.b64encode(audio_bytes).decode('utf-8') if audio_bytes else None
    
    return {
        "text_response": answer,
        "audio_response": audio_b64
    }

@app.function(
    image=image,
    secrets=[
        modal.Secret.from_name("google-gemini-secret"),
        modal.Secret.from_name("elevenlabs-secret"),
        modal.Secret.from_name("nebius-secret")
    ],
    volumes={"/data": volume}
)
@modal.asgi_app()
def fastapi_app():
    return web_app
