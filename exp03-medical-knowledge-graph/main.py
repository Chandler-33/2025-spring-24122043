import os
import sys

# 确保能导入模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.core_pipeline import init_models, process_documents
from utils.data_processor import DataProcessor

def main():
    print("=== 开始多源融合实验流程 (Fused Pipeline) ===")
    
    # 1. 初始化模型
    extractor, model, tokenizer = init_models()
    
    # 2. 加载所有数据源
    all_docs = []
    
    # 配置
    sources = [
        ("Open-Patients", os.path.join("data", "01_raw", "open_patients", "Open-Patients.jsonl")),
        ("PubMed", os.path.join("data", "02_intermediate", "pubmed_merged.jsonl")),
        ("PDFs", os.path.join("data", "02_intermediate", "pdf_converted.jsonl"))
    ]
    
    for name, path in sources:
        print(f"\n加载数据源: {name}...")
        if os.path.exists(path):
            docs = DataProcessor.load_json_data(path)
            if docs:
                # 标记来源
                for doc in docs:
                    doc['source_type'] = name
                
                all_docs.extend(docs)
                print(f"- 成功加载 {len(docs)} 条数据")
            else:
                print(f"- 数据源为空: {path}")
        else:
            print(f"- 文件不存在: {path}")
            
    print(f"\n总计加载 {len(all_docs)} 条待处理文档")
    
    if not all_docs:
        print("错误: 没有可处理的数据")
        return

    # 3. 统一处理
    print(f"\n开始智能处理 (总共 {len(all_docs)} 条)...")
    # 恢复全量处理
    processed_results = process_documents(
        all_docs, 
        extractor, 
        model, 
        tokenizer, 
        source_name="Fused-Dataset",
        limit=None
    )
    
    # 4. 保存融合结果
    output_dir = os.path.join("data", "processed_fused")
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存 JSON
    json_file = os.path.join(output_dir, "knowledge_graph_data.json")
    DataProcessor.save_json_data(processed_results, json_file)
    
    # 保存 Neo4j CSV
    neo4j_dir = os.path.join(output_dir, "neo4j_import")
    DataProcessor.save_to_neo4j_format(processed_results, neo4j_dir)
    
    print(f"\n=== 融合流程完成 ===")
    print(f"总计提取并保存文档数: {len(processed_results)}")
    print(f"完整数据已保存至: {json_file}")
    print(f"Neo4j 导入文件已生成至: {neo4j_dir}")

if __name__ == "__main__":
    main()
