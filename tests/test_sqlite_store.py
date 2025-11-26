import sys
sys.path.insert(0, '/Users/pranjal/hugging/assistant')

from backend.sqlite_store import SQLiteVectorStore
import tempfile
import os

def test_sqlite_store():
    """Test basic SQLite vector store functionality"""
    
    # Use temp file for testing
    temp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    temp_db.close()
    
    try:
        print("🧪 Testing SQLite Vector Store...")
        
        # Initialize store
        store = SQLiteVectorStore(db_path=temp_db.name)
        print("✅ Store initialized")
        
        # Test storing a memory
        memory_data = {
            "text": "Met John at the coffee shop",
            "image_embedding": [0.1] * 512,  # Dummy 512-dim vector
            "text_embedding": [0.2] * 4096,  # Dummy 4096-dim vector
            "metadata": {
                "name": "John",
                "type": "person",
                "location": "coffee shop",
                "tags": ["friend", "meeting"]
            }
        }
        
        memory_id = store.store_memory(memory_data)
        print(f"✅ Stored memory: {memory_id}")
        
        # Test counting
        count = store.count_memories()
        print(f"✅ Total memories: {count}")
        assert count == 1, "Should have 1 memory"
        
        # Test retrieval
        retrieved = store.get_memory(memory_id)
        print(f"✅ Retrieved memory: {retrieved['metadata']['name']}")
        assert retrieved is not None
        assert retrieved['text'] == "Met John at the coffee shop"
        
        # Test image search
        query_vector = [0.1] * 512  # Similar to stored vector
        results = store.search_memory(query_vector, collection_type="image", limit=5)
        print(f"✅ Image search found {len(results)} results")
        assert len(results) > 0
        assert results[0]['score'] > 0.99  # Should be very similar
        
        # Test text search
        query_vector = [0.2] * 4096  # Similar to stored vector
        results = store.search_memory(query_vector, collection_type="text", limit=5)
        print(f"✅ Text search found {len(results)} results")
        assert len(results) > 0
        assert results[0]['score'] > 0.99  # Should be very similar
        
        # Test deletion
        deleted = store.delete_memory(memory_id)
        print(f"✅ Deleted memory: {deleted}")
        assert deleted == True
        
        count = store.count_memories()
        assert count == 0, "Should have 0 memories after deletion"
        
        print("\n🎉 All tests passed!")
        
    finally:
        # Cleanup
        if os.path.exists(temp_db.name):
            os.remove(temp_db.name)
            print(f"🧹 Cleaned up test database")

if __name__ == "__main__":
    test_sqlite_store()
