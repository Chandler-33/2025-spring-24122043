import chromadb
import uuid
from chromadb.config import Settings

def get_chroma_client():
    """
    初始化 ChromaDB 客户端 (PersistentClient 用于本地持久化)
    """
    try:
        # 使用持久化客户端，数据保存在本地 chroma_db 文件夹
        client = chromadb.PersistentClient(path="./chroma_db")
        print("Successfully initialized ChromaDB client.")
        return client
    except Exception as e:
        print(f"Failed to initialize ChromaDB client: {e}")
        return None

def setup_chroma_collection(client, collection_name):
    """
    获取或创建集合
    """
    try:
        # get_or_create_collection 自动处理是否存在的情况
        collection = client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
        print(f"Collection '{collection_name}' ready.")
        return collection
    except Exception as e:
        print(f"Failed to setup Chroma collection: {e}")
        return None

def insert_data(collection, data, embedding_model):
    """
    插入数据到 ChromaDB
    data: list of dict, e.g. [{"content": "...", "metadata": {...}}]
    """
    if not data:
        return False
    
    try:
        documents = [item['content'] for item in data]
        metadatas = [item.get('metadata', {}) for item in data]
        ids = [str(uuid.uuid4()) for _ in data]
        
        # 使用 embedding_model 生成向量
        # 注意：Chroma 可以自动处理 embedding，也可以手动传入
        # 这里我们手动传入以保持与原逻辑一致，或者是让 Chroma 自动调用模型？
        # 为保持简单和控制，我们假设 embedding_model 可以在这里调用，
        # 但 Chroma 的 python 客户端通常接受 embeddings 列表或 embedding function。
        # 这里我们先生成 embeddings。
        
        embeddings = embedding_model.encode(documents).tolist()

        collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Inserted {len(data)} items into ChromaDB.")
        return True
    except Exception as e:
        print(f"Failed to insert data into ChromaDB: {e}")
        return False

def search_similar_chunks(collection, query_text, embedding_model, top_k=3):
    """
    搜索相似文本块
    """
    try:
        # 生成查询向量
        query_embedding = embedding_model.encode([query_text]).tolist()
        
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=top_k
        )
        
        # 解析结果
        # results 结构: {'ids': [['id1', ...]], 'distances': [[0.1, ...]], 'metadatas': [[{...}, ...]], 'documents': [['text', ...]]}
        parsed_results = []
        if results['documents']:
            for i in range(len(results['documents'][0])):
                parsed_results.append({
                    'id': results['ids'][0][i],
                    'score': results['distances'][0][i], # 注意：Chroma 默认距离越小越相似（如果是 L2），cosine 也是距离
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i]
                })
        
        return parsed_results
    except Exception as e:
        print(f"Failed to search ChromaDB: {e}")
        return []
