import os
import time
import logging
import chromadb

# 1. Setup local directories
# We'll store the actual JPEGs here on your Mac
STORAGE_DIR = "storage/frames"
os.makedirs(STORAGE_DIR, exist_ok=True)

# 2. Setup local Vector Database (The Memory Bank)
# This creates a folder called 'memory_db' to store the AI embeddings
chroma_client = chromadb.PersistentClient(path="./memory_db")
collection = chroma_client.get_or_create_collection(name="memory_bank")

# Constant required by main.py
BUCKET_NAME = "local-frames"

def upload_frame(image_bytes):
    """
    Saves the raw bytes as a JPG on your Mac.
    Returns: (local_path, timestamp_string)
    """
    timestamp = str(int(time.time()))
    filename = f"frame_{timestamp}.jpg"
    filepath = os.path.abspath(os.path.join(STORAGE_DIR, filename))
    
    with open(filepath, "wb") as f:
        f.write(image_bytes)
        
    # main.py expects a URL/Path and a timestamp
    url = f"/storage/frames/{filename}"
    return url, timestamp

def store_frame_record(image_url, embedding, timestamp):
    """
    Saves the AI's 'thought' (embedding) into the local vector DB.
    """
    # Convert embedding to list if it's a numpy array/tensor
    vector = embedding.tolist() if hasattr(embedding, 'tolist') else embedding
    
    collection.add(
        embeddings=[vector],
        metadatas=[{"timestamp": timestamp, "image_url": image_url}],
        ids=[timestamp]
    )
    
    # main.py expects the returned record to have an 'id'
    return {"id": timestamp, "image_url": image_url, "timestamp": timestamp}

def get_latest_frame():
    """
    Checks the local folder and returns the most recent image.
    """
    files = [f for f in os.listdir(STORAGE_DIR) if f.endswith('.jpg')]
    if not files:
        return None
    
    # Get the file with the highest timestamp
    latest_file = sorted(files)[-1]
    url = f"/storage/frames/{latest_file}"
    ts = latest_file.replace("frame_", "").replace(".jpg", "")
    
    return {"image_url": url, "timestamp": ts}

# --- Real reset function ---

def reset_memory():
    """
    Wipe ALL stored frames:
    1. Delete all embeddings from ChromaDB
    2. Delete all JPEG files from storage/frames/
    Returns counts for the API response.
    """
    # 1. Clear ChromaDB
    all_ids = collection.get()["ids"]
    deleted_embeddings = len(all_ids)
    if all_ids:
        collection.delete(ids=all_ids)

    # 2. Delete JPEG files from disk
    deleted_files = 0
    for f in os.listdir(STORAGE_DIR):
        if f.endswith(".jpg"):
            try:
                os.remove(os.path.join(STORAGE_DIR, f))
                deleted_files += 1
            except OSError:
                pass

    logging.info("Memory reset: %d embeddings, %d files deleted.", deleted_embeddings, deleted_files)
    return {"deleted_embeddings": deleted_embeddings, "deleted_files": deleted_files}


# --- Mocking Supabase for backward-compat with debug route ---

class MockSupabaseTable:
    def delete(self): return self
    def gte(self, col, val): return self
    def select(self, fields): return self
    def order(self, col, desc=True): return self
    def execute(self):
        # When debug() calls this, we give it the local data
        results = collection.get()
        data = []
        for i in range(len(results['ids'])):
            data.append({
                "id": results['ids'][i],
                "timestamp": results['metadatas'][i]['timestamp'],
                "image_url": results['metadatas'][i]['image_url'],
                "embedding": [0.1, 0.2] # Dummy preview for debug screen
            })
        class Result: data = []
        res = Result()
        res.data = data
        return res

class MockSupabaseClient:
    def table(self, name): return MockSupabaseTable()
    @property
    def storage(self):
        class MockStorage:
            def from_(self, name): return self
            def list(self, folder): return []
            def remove(self, paths): return True
        return MockStorage()

def get_client():
    """Returns a dummy client so the Debug route doesn't crash."""
    return MockSupabaseClient()

