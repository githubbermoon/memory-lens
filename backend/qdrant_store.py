import uuid
from typing import List, Dict, Optional
from qdrant_client import QdrantClient, models

class QdrantVectorStore:
    """
    Local vector store using Qdrant for storing memories with embeddings.
    """
    
    def __init__(self, location: str = ":memory:", collection_name: str = "memories"):
        """Initialize Qdrant client and collection."""
        self.client = QdrantClient(location=location)
        self.collection_name = collection_name
        self._init_collection()
    
    def _init_collection(self):
        """Create collection if it doesn't exist."""
        try:
            self.client.get_collection(collection_name=self.collection_name)
            print(f"Collection '{self.collection_name}' already exists.")
        except Exception:
            self.client.recreate_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "image": models.VectorParams(size=512, distance=models.Distance.COSINE),
                    "text": models.VectorParams(size=512, distance=models.Distance.COSINE),
                },
            )
            print(f"Collection '{self.collection_name}' created.")

    def store_memory(self, memory_data: Dict, user_id: str) -> str:
        """
        Store a memory with embeddings and metadata for a specific user.
        """
        memory_id = str(uuid.uuid4())
        
        payload = {
            "text": memory_data.get("text", ""),
            "metadata": memory_data.get("metadata", {}),
            "user_id": user_id,
        }

        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=memory_id,
                    vector={
                        "image": memory_data.get("image_embedding"),
                        "text": memory_data.get("text_embedding"),
                    },
                    payload=payload,
                )
            ],
            wait=True,
        )
        
        print(f"Stored memory {memory_id} for user {user_id}")
        return memory_id

    def search_memory(
        self, 
        query_vector: List[float], 
        user_id: str,
        collection_type: str = "text", 
        limit: int = 5
    ) -> List[Dict]:
        """
        Search for similar memories for a specific user.
        """
        search_result = self.client.search(
            collection_name=self.collection_name,
            query_vector=(collection_type, query_vector),
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id",
                        match=models.MatchValue(value=user_id),
                    )
                ]
            ),
            limit=limit,
        )
        
        results = []
        for hit in search_result:
            results.append({
                "id": hit.id,
                "score": hit.score,
                "payload": hit.payload,
            })
            
        print(f"Found {len(results)} matches for {collection_type} search for user {user_id}")
        return results
