"""
Reasoning Agent for MemoryLens

Uses a local/Modal OpenAI-compatible Qwen2.5-VL model for reasoning.
No external API dependencies required when running with local endpoints.
"""

import json
import os
from typing import Dict, Any, Optional, List
import requests
from backend.tools import ToolRegistry

class ReasoningAgent:
    """
    MemoryLens reasoning agent using an OpenAI-compatible Qwen-VL API (local/Modal preferred).
    Provides intelligent, structured reasoning for user queries.
    """
    
    def __init__(self):
        self.registry = ToolRegistry()
        self.client = self._init_client()
        # Allow overriding model via env for local Modal deployment
        self.model = os.environ.get("LOCAL_LLM_MODEL", "Qwen/Qwen2.5-VL-72B-Instruct")
    
    def _init_client(self):
        """Initialize OpenAI-compatible client (local Modal or Nebius)"""
        from openai import OpenAI
        
        # Prefer local Modal-style endpoint when NEBIUS is removed
        base_url = os.environ.get("LOCAL_LLM_BASE_URL")
        api_key = os.environ.get("LOCAL_LLM_API_KEY")

        # Fallback to Nebius settings if local not provided
        if not base_url:
            base_url = "https://api.studio.nebius.ai/v1/"
            api_key = api_key or os.environ.get("NEBIUS_API_KEY")

        if not api_key or not base_url:
            print("Warning: LLM API key/base URL not set. Reasoning will fail.")
            return None
        
        return OpenAI(
            base_url=base_url,
            api_key=api_key
        )
    
    def reason(self, user_query: str, has_image: bool = False, search_results: List[Dict] = None) -> str:
        """
        Generate reasoning and tool calls for user query using Nebius API.
        """
        if not self.client:
            return self._get_fallback_response(user_query, has_image, search_results)
            
        prompt = self._build_prompt(user_query, has_image, search_results)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that outputs only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1, # Low temperature for consistent JSON
                max_tokens=1024,
                response_format={"type": "json_object"} # Force JSON mode if supported, otherwise prompt handles it
            )
            
            return response.choices[0].message.content
        
        except Exception as e:
            print(f"Nebius Reasoning Error: {e}")
            # Fallback to rule-based response on error
            return self._get_fallback_response(user_query, has_image, search_results)

    def _get_fallback_response(self, user_query: str, has_image: bool, search_results: List[Dict] = None) -> str:
        """Generate fallback response based on simple rules"""
        
        # If we have search results, synthesize a simple answer
        if search_results:
            if len(search_results) == 0:
                msg = "I couldn't find any matching memories."
            else:
                # Summarize top result
                top_result = search_results[0]
                metadata = top_result.get("payload", {}).get("metadata", {})
                name = metadata.get("name", "Unknown")
                desc = metadata.get("description", "No description")
                msg = f"I found a memory about {name}: {desc}"
                
            return json.dumps({
                "final": msg,
                "tts": msg
            })
            
        query_lower = user_query.lower()
        
        # OCR request
        if has_image and ("read" in query_lower or "text" in query_lower):
            return json.dumps({
                "plan": [
                    {"action": "QWEN_VL_OCR", "params": {"image": "user_image"}},
                    {"action": "TTS", "params": {"text": "$QWEN_VL_OCR.output"}}
                ]
            })
        
        # Person/object identification
        elif has_image and ("who" in query_lower or "what" in query_lower or "identify" in query_lower):
            return json.dumps({
                "plan": [
                    {"action": "IMAGE_EMBED", "params": {"image": "user_image"}},
                    {"action": "MEMORY_SEARCH", "params": {
                        "embedding": "$IMAGE_EMBED.output",
                        "type": "image",
                        "limit": 3
                    }}
                ]
            })
        
        # Save memory
        elif has_image and ("remember" in query_lower or "save" in query_lower):
            return json.dumps({
                "plan": [
                    {"action": "IMAGE_CAPTION", "params": {"image": "user_image"}},
                    {"action": "IMAGE_EMBED", "params": {"image": "user_image"}},
                    {"action": "TEXT_EMBED", "params": {"text": user_query}},
                    {"action": "SAVE_MEMORY", "params": {
                        "text": f"{user_query}. $IMAGE_CAPTION.output",
                        "metadata": {"type": "person", "description": user_query},
                        "image_embedding": "$IMAGE_EMBED.output",
                        "text_embedding": "$TEXT_EMBED.output"
                    }}
                ]
            })
        
        # Text query
        elif not has_image and ("when" in query_lower or "where" in query_lower or "who" in query_lower):
            return json.dumps({
                "plan": [
                    {"action": "TEXT_EMBED", "params": {"text": user_query}},
                    {"action": "MEMORY_SEARCH", "params": {
                        "embedding": "$TEXT_EMBED.output",
                        "type": "text",
                        "limit": 5
                    }}
                ]
            })
        
        # Default response
        else:
            return json.dumps({
                "final": f"I understand you're asking: {user_query}. Could you be more specific?",
                "tts": f"I understand you're asking: {user_query}. Could you be more specific?"
            })
    
    def _build_prompt(self, user_query: str, has_image: bool, search_results: List[Dict] = None) -> str:
        """Build the prompt for the reasoning agent"""
        
        tools_desc = self.registry.get_tools_description()
        
        # System prompt
        system_prompt = f"""You are MemoryLens, an AI assistant for blind and low-vision users.

Available tools:
{tools_desc}

RULES:
- If user asks to read text from image → use QWEN_VL_OCR
- If user asks "who/what is this?" with image → use IMAGE_EMBED then MEMORY_SEARCH
- If user asks to remember something → use IMAGE_CAPTION, IMAGE_EMBED, TEXT_EMBED, then SAVE_MEMORY
- If user asks about past memories → use TEXT_EMBED then MEMORY_SEARCH
- Always include TTS for final responses

OUTPUT FORMAT - Respond ONLY with valid JSON:

Single tool:
{{"action": "TOOL_NAME", "params": {{...}}}}

Multi-step plan:
{{"plan": [{{"action": "...", "params": {{...}}}}, ...]}}

Final answer:
{{"final": "message", "tts": "message"}}

Use "$TOOL_NAME.output" to reference previous tool outputs.
Use "user_image" to reference uploaded image.
"""
        
        # Add search results context if available
        if search_results:
            context = "\n\nSEARCH RESULTS:\n"
            for i, result in enumerate(search_results[:3]):
                metadata = result.get("payload", {}).get("metadata", {})
                context += f"\n{i+1}. {metadata.get('name', 'Unknown')}: {metadata.get('description', 'No description')}\n"
            system_prompt += context
            system_prompt += "\nProvide a final answer based on these results.\n"
        
        # Build full prompt
        user_message = f"User query: {user_query}\n"
        if has_image:
            user_message += "User has uploaded an image.\n"
        
        user_message += "\nRespond with JSON only:"
        
        full_prompt = f"{system_prompt}\n\n{user_message}"
        
        return full_prompt
    
    def reason_with_results(self, user_query: str, search_results: List[Dict]) -> str:
        """Generate final answer based on search results"""
        response = self.reason(user_query, has_image=False, search_results=search_results)

        # If the model still returns a plan, fall back to a simple summary
        try:
            cleaned = response.strip()
            if cleaned.startswith("```"):
                lines = cleaned.split("\n")
                cleaned = "\n".join(lines[1:-1])
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:].strip()
            parsed = json.loads(cleaned)
            if "final" in parsed:
                return response
        except Exception:
            pass

        # Build deterministic final answer from search results
        if not search_results:
            msg = "I couldn't find any matching memories."
        else:
            top = search_results[0]
            metadata = top.get("payload", {}).get("metadata", {})
            name = metadata.get("name", "someone or something")
            desc = metadata.get("description", "No description available.")
            msg = f"I found a memory about {name}: {desc}"

        return json.dumps({
            "final": msg,
            "tts": msg
        })
