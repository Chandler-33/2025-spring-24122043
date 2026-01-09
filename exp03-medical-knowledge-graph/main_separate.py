import os
import sys

# 添加项目根目录到路径，确保能导入模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core_pipeline import init_models, process_documents
from utils.data_processor import DataProcessor

def main():
    print("=== 开始分别处理实验流程 (Separate Processing) ===")
    
    # 1. 初始化模型 (只初始化一次)
    extractor, model, tokenizer = init_models()
    
    # 定义数据源配置
    data_sources = [
        {
            "name": "Open-Patients",
            "path": os.path.join("data", "01_raw", "open_patients", "Open-Patients.jsonl"),
            "limit": 1  # 极小测试限制
        },
        {
            "name": "PubMed",
            "path": os.path.join("data", "02_intermediate", "pubmed_merged.jsonl"),
            "limit": 1
        },
        {
            "name": "PDFs",
            "path": os.path.join("data", "02_intermediate", "pdf_converted.jsonl"),
            "limit": 1
        }
    ]
    
    output_base_dir = os.path.join("data", "processed_separate")
    os.makedirs(output_base_dir, exist_ok=True)
    
    # 2. 依次处理每个数据源
    for source in data_sources:
        print(f"\n\n>>> 开始处理数据源: {source['name']} <<<")
        
        # 加载数据
        if not os.path.exists(source['path']):
            print(f"错误: 文件不存在 {source['path']}")
            continue
            
        docs = DataProcessor.load_json_data(source['path'])
        if not docs:
            print(f"警告: 数据源 {source['name']} 为空")
            continue
            
        print(f"加载了 {len(docs)} 条文档")
        
        # 处理数据
        processed_docs = process_documents(
            docs, 
            extractor, 
            model, 
            tokenizer, 
            source_name=source['name'],
            limit=source['limit']
        )
        
        # 保存单个结果
        output_file = os.path.join(output_base_dir, f"processed_{source['name'].lower()}.json")
        DataProcessor.save_json_data(processed_docs, output_file)
        
        # 同时保存为 Neo4j 格式 (方便单独导入查看)
        neo4j_dir = os.path.join(output_base_dir, f"neo4j_{source['name'].lower()}")
        DataProcessor.save_to_neo4j_format(processed_docs, neo4j_dir)
        
        print(f"数据源 {source['name']} 处理完成")
        print(f"- JSON结果: {output_file}")
        print(f"- Neo4j CSV: {neo4j_dir}")

    print("\n=== 所有数据源分别处理完成 ===")

if __name__ == "__main__":
    main()
