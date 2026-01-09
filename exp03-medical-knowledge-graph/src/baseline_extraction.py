import os
import json
import re

def main():
    # 定义常见肺癌相关基因列表（规则提取的基线）
    TARGET_GENES = [
        'EGFR', 'ALK', 'KRAS', 'TP53', 'ROS1', 'BRAF', 'MET', 'RET', 'HER2', 'ERBB2',
        'PIK3CA', 'AKT1', 'NRAS', 'MAP2K1', 'NTRK1', 'NTRK2', 'NTRK3'
    ]
    
    # 输入输出路径
    input_file = os.path.join('data', '01_raw', 'open_patients', 'Open-Patients.jsonl')
    output_file = os.path.join('data', '02_intermediate', 'baseline_extraction_results.jsonl')
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    print(f"Starting baseline extraction (Rule-based) from {input_file}...")
    
    processed_count = 0
    total_genes_found = 0
    
    extracted_data = []
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f_in:
            for line in f_in:
                if not line.strip():
                    continue
                
                try:
                    record = json.loads(line)
                    text = record.get('description', '') or record.get('text', '')
                    
                    if not text:
                        continue
                        
                    # 规则提取逻辑：简单的关键词匹配
                    # 使用正则边界匹配，避免部分匹配（如 'ALK' 匹配到 'WALK'）
                    found_genes = []
                    for gene in TARGET_GENES:
                        # re.IGNORECASE 让匹配不区分大小写
                        # \b 表示单词边界
                        if re.search(r'\b' + re.escape(gene) + r'\b', text, re.IGNORECASE):
                            found_genes.append(gene)
                    
                    # 记录结果
                    if found_genes:
                        extracted_record = {
                            "original_id": record.get("_id", "unknown"),
                            "extracted_genes": found_genes,
                            "method": "rule_based_baseline"
                        }
                        extracted_data.append(extracted_record)
                        total_genes_found += len(found_genes)
                        
                    processed_count += 1
                    
                    if processed_count % 10 == 0:
                        print(f"Processed {processed_count} records...", end='\r')
                        
                except json.JSONDecodeError:
                    continue
                    
    except FileNotFoundError:
        print(f"Error: Input file {input_file} not found.")
        return

    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f_out:
        for item in extracted_data:
            f_out.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print(f"\nBaseline extraction completed.")
    print(f"Processed {processed_count} documents.")
    print(f"Total genes extracted: {total_genes_found}")
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    main()
