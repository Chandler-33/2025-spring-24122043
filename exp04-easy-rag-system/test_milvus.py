from pymilvus import MilvusClient
import os

try:
    print("Attempting to initialize MilvusClient...")
    db_path = "./test_milvus.db"
    if os.path.exists(db_path):
        try:
            os.remove(db_path)
        except:
            pass
            
    client = MilvusClient(db_path)
    print("MilvusClient initialized successfully.")
    
    # Create a collection
    col_name = "test_collection"
    if client.has_collection(col_name):
        client.drop_collection(col_name)
    
    # Quick test
    client.create_collection(col_name, dimension=4)
    data = [{"id": i, "vector": [0.1, 0.2, 0.3, 0.4], "text": f"text_{i}"} for i in range(5)]
    client.insert(col_name, data)
    print("Data inserted successfully.")
    
    print("Milvus Lite check PASSED.")
except Exception as e:
    print(f"Error: {e}")
