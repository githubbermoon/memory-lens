import sqlite3
import json
import numpy as np
from typing import List, Dict, Optional
import os

class SQLiteVectorStore:
    """
    Local vector store using SQLite for storing memories with embeddings.
    Supports cosine similarity search for both image and text embeddings.
    """
    
    def __init__(self, db_path: str = "/data/memorylens.db"):
        """Initialize SQLite database for vector storage"""
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        """Create tables if they don't exist"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create memories table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                user_id TEXT,
                text TEXT,
                image_embedding TEXT,
                text_embedding TEXT,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create index on created_at for faster queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_created_at 
            ON memories(created_at DESC)
        """)
        
        # Create index on user_id for faster queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_user_id
            ON memories(user_id)
        """)
        
        conn.commit()
        conn.close()
        print(f"SQLite vector store initialized at {self.db_path}")
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        if vec1.shape != vec2.shape:
            print(
                f"Warning: embedding dimension mismatch ({vec1.shape} vs {vec2.shape}). "
                "Skipping similarity computation."
            )
            return 0.0
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    def store_memory(self, memory_data: Dict, user_id: str) -> str:
        """
        Store a memory with embeddings and metadata for a specific user.
        
        Args:
            memory_data: Dict containing:
                - text: str
                - image_embedding: List[float] (optional)
                - text_embedding: List[float] (optional)
                - metadata: Dict
            user_id: The ID of the user.
        
        Returns:
            memory_id: str
        """
        import uuid
        memory_id = str(uuid.uuid4())
        
        # Serialize embeddings and metadata to JSON
        image_emb_json = json.dumps(memory_data.get("image_embedding")) if "image_embedding" in memory_data else None
        text_emb_json = json.dumps(memory_data.get("text_embedding")) if "text_embedding" in memory_data else None
        metadata_json = json.dumps(memory_data.get("metadata", {}))
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO memories (id, user_id, text, image_embedding, text_embedding, metadata)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            memory_id,
            user_id,
            memory_data.get("text", ""),
            image_emb_json,
            text_emb_json,
            metadata_json
        ))
        
        conn.commit()
        conn.close()
        
        print(f"Stored memory {memory_id} for user {user_id}")
        return memory_id
    
import logging

# ... (other imports)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

class SQLiteVectorStore:
# ... (existing code)
    def search_memory(
        self, 
        query_vector: List[float], 
        user_id: str,
        collection_type: str = "text", 
        limit: int = 5
    ) -> List[Dict]:
        """
        Search for similar memories for a specific user using cosine similarity.
        
        Args:
            query_vector: The query embedding vector
            user_id: The ID of the user.
            collection_type: "image" or "text" to determine which embedding to search
            limit: Maximum number of results to return
        
        Returns:
            List of matching memories with similarity scores
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Determine which embedding column to use
        embedding_column = "image_embedding" if collection_type == "image" else "text_embedding"
        
        # Fetch all memories for the user with the relevant embedding
        cursor.execute(f"""
            SELECT id, text, image_embedding, text_embedding, metadata
            FROM memories
            WHERE user_id = ? AND {embedding_column} IS NOT NULL
        """, (user_id,))
        
        rows = cursor.fetchall()
        conn.close()
        
        # Calculate similarities
        results = []
        for row in rows:
            memory_id, text, image_emb_json, text_emb_json, metadata_json = row
            
            # Parse the relevant embedding
            if collection_type == "image":
                stored_vector = json.loads(image_emb_json) if image_emb_json else None
            else:
                stored_vector = json.loads(text_emb_json) if text_emb_json else None
            
            if stored_vector is None:
                continue
            
            # Calculate similarity
            similarity = self._cosine_similarity(query_vector, stored_vector)
            
            results.append({
                "id": memory_id,
                "score": similarity,
                "payload": {
                    "text": text,
                    "metadata": json.loads(metadata_json) if metadata_json else {}
                }
            })
        
        # Sort by similarity score (descending) and limit
        results.sort(key=lambda x: x["score"], reverse=True)
        top_results = results[:limit]
        
        # Log the search query and results
        logging.info(f"User '{user_id}' searched for '{collection_type}' with query vector hash {hash(str(query_vector))}.")
        log_results = []
        for res in top_results:
            log_results.append({
                "memory_id": res["id"],
                "score": res["score"]
            })
        logging.info(f"Top {limit} results: {json.dumps(log_results, indent=2)}")
        
        print(f"Found {len(top_results)} matches for {collection_type} search for user {user_id}")
        return top_results
    
    def get_memory(self, memory_id: str) -> Optional[Dict]:
        """Retrieve a specific memory by ID"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, text, image_embedding, text_embedding, metadata, created_at
            FROM memories
            WHERE id = ?
        """, (memory_id,))
        
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            return None
        
        memory_id, text, image_emb_json, text_emb_json, metadata_json, created_at = row
        
        return {
            "id": memory_id,
            "text": text,
            "image_embedding": json.loads(image_emb_json) if image_emb_json else None,
            "text_embedding": json.loads(text_emb_json) if text_emb_json else None,
            "metadata": json.loads(metadata_json) if metadata_json else {},
            "created_at": created_at
        }
    
    def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory by ID"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        deleted = cursor.rowcount > 0
        
        conn.commit()
        conn.close()
        
        return deleted
    
    def count_memories(self) -> int:
        """Get total count of stored memories"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM memories")
        count = cursor.fetchone()[0]
        
        conn.close()
        return count
