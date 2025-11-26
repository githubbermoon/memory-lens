"""
Tool Registry for MemoryLens Reasoning Agent

Defines all available tools, their schemas, and implementations.
"""

from typing import Dict, Any, Callable, List
import base64
from backend import ai_utils, qdrant_store
from PIL import Image
import io

class ToolRegistry:
    """Registry of all available tools for the reasoning agent"""
    
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}
        self._register_all_tools()
    
    def _register_all_tools(self):
        """Register all available tools"""
        
        # OCR Tool
        self.register_tool(
            name="QWEN_VL_OCR",
            description="Extract all visible text from an image using Qwen2.5-VL",
            params_schema={
                "image": "bytes or base64 string"
            },
            implementation=self._qwen_vl_ocr
        )
        
        # Image Caption Tool
        self.register_tool(
            name="IMAGE_CAPTION",
            description="Generate detailed description of image content",
            params_schema={
                "image": "bytes or base64 string"
            },
            implementation=self._image_caption
        )
        
        # Text Embedding Tool
        self.register_tool(
            name="TEXT_EMBED",
            description="Create text embeddings using Nebius",
            params_schema={
                "text": "string"
            },
            implementation=self._text_embed
        )
        
        # Image Embedding Tool
        self.register_tool(
            name="IMAGE_EMBED",
            description="Create image embeddings using local CLIP",
            params_schema={
                "image": "bytes or base64 string"
            },
            implementation=self._image_embed
        )
        
        # Memory Search Tool
        self.register_tool(
            name="MEMORY_SEARCH",
            description="Search vector memory store for similar items",
            params_schema={
                "embedding": "list of floats",
                "type": "string (image or text)",
                "limit": "integer (default 5)"
            },
            implementation=self._memory_search
        )
        
        # Save Memory Tool
        self.register_tool(
            name="SAVE_MEMORY",
            description="Store a new memory with embeddings and metadata",
            params_schema={
                "text": "string",
                "metadata": "dict",
                "image_embedding": "list of floats (optional)",
                "text_embedding": "list of floats (optional)"
            },
            implementation=self._save_memory
        )
        
        # TTS Tool
        self.register_tool(
            name="TTS",
            description="Convert text to speech using ElevenLabs",
            params_schema={
                "text": "string"
            },
            implementation=self._tts
        )
    
    def register_tool(self, name: str, description: str, params_schema: Dict, implementation: Callable):
        """Register a new tool"""
        self.tools[name] = {
            "name": name,
            "description": description,
            "params_schema": params_schema,
            "implementation": implementation
        }
    
    def get_tool(self, name: str) -> Dict[str, Any]:
        """Get tool definition by name"""
        return self.tools.get(name)
    
    def list_tools(self) -> List[str]:
        """List all available tool names"""
        return list(self.tools.keys())
    
    def execute_tool(self, name: str, params: Dict[str, Any], user_id: str = None) -> Any:
        """Execute a tool with given parameters"""
        tool = self.get_tool(name)
        if not tool:
            raise ValueError(f"Tool '{name}' not found")
        
        implementation = tool["implementation"]
        
        # Pass user_id to tools that need it
        if name in ["MEMORY_SEARCH", "SAVE_MEMORY"]:
            params["user_id"] = user_id
            
        return implementation(**params)
    
    # Tool Implementations
    
    def _qwen_vl_ocr(self, image) -> str:
        """Extract text from image using Gemini OCR"""
        image_bytes = self._process_image_input(image)
        return ai_utils.extract_text(image_bytes)
    
    def _image_caption(self, image) -> str:
        """Generate image caption using Gemini"""
        image_bytes = self._process_image_input(image)
        return ai_utils.generate_caption(image_bytes)
    
    def _text_embed(self, text: str) -> List[float]:
        """Create text embedding using local CLIP"""
        from backend.main import get_local_text_embedding
        return get_local_text_embedding(text)
    
    def _image_embed(self, image) -> List[float]:
        """Create image embedding using local CLIP"""
        from backend.main import get_local_image_embedding
        image_bytes = self._process_image_input(image)
        return get_local_image_embedding(image_bytes)
    
    def _memory_search(self, embedding: List[float], user_id: str, type: str = "text", limit: int = 5) -> List[Dict]:
        """Search memory store"""
        store = qdrant_store.QdrantVectorStore()
        return store.search_memory(embedding, user_id=user_id, collection_type=type, limit=limit)
    
    def _save_memory(
        self, 
        text: str, 
        metadata: Dict,
        user_id: str,
        image_embedding: List[float] = None, 
        text_embedding: List[float] = None
    ) -> str:
        """Save memory to store"""
        store = qdrant_store.QdrantVectorStore()
        memory_data = {
            "text": text,
            "metadata": metadata
        }
        if image_embedding:
            memory_data["image_embedding"] = image_embedding
        if text_embedding:
            memory_data["text_embedding"] = text_embedding
        
        return store.store_memory(memory_data, user_id=user_id)
    
    def _tts(self, text: str) -> bytes:
        """Convert text to speech"""
        return ai_utils.generate_audio(text)
    
    def _process_image_input(self, image) -> bytes:
        """Process image input (bytes or base64) to bytes"""
        if isinstance(image, bytes):
            return image
        elif isinstance(image, str):
            # Assume base64
            return base64.b64decode(image)
        else:
            raise ValueError(f"Invalid image type: {type(image)}")
    
    def get_tools_description(self) -> str:
        """Get formatted description of all tools for prompt"""
        descriptions = []
        for name, tool in self.tools.items():
            params = ", ".join([f"{k}: {v}" for k, v in tool["params_schema"].items()])
            descriptions.append(f"- {name}({params}): {tool['description']}")
        return "\n".join(descriptions)
