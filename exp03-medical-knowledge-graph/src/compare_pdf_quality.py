import os
import json
import glob
from pypdf import PdfReader

# 假设这代表一个“未清洗”的提取逻辑，不进行任何后处理
def extract_raw_text_from_pdf(pdf_path):
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        return f"Error reading PDF: {str(e)}"

def main():
    # 定义输入路径
    pdf_dir = os.path.join('data', '01_raw', 'pdfs')
    open_patients_file = os.path.join('data', '01_raw', 'open_patients', 'Open-Patients.jsonl')
    output_file = os.path.join('data', '02_intermediate', 'data_quality_comparison.jsonl')
    
    results = []
    
    # 1. 采样 PDF 数据 (代表"脏"数据，包含格式问题)
    pdf_files = glob.glob(os.path.join(pdf_dir, '*.pdf'))
    print(f"Sampling {len(pdf_files)} PDF files...")
    
    for pdf_path in pdf_files[:3]: # 取前3个样本
        raw_text = extract_raw_text_from_pdf(pdf_path)
        # 截取一段文本展示其"脏"的程度
        snippet = raw_text[:500].replace('\n', '\\n')
        
        results.append({
            "source_type": "PDF (Raw/Noisy)",
            "filename": os.path.basename(pdf_path),
            "text_snippet": snippet,
            "quality_note": "Contains layout artifacts, headers, footers, potential encoding issues."
        })

    # 2. 采样 Open-Patients 数据 (代表"干净"数据)
    print(f"Sampling Open-Patients data...")
    try:
        with open(open_patients_file, 'r', encoding='utf-8') as f:
            count = 0
            for line in f:
                if count >= 3: break
                record = json.loads(line)
                text = record.get('description', '')
                snippet = text[:500].replace('\n', '\\n')
                
                results.append({
                    "source_type": "Open-Patients (Clean)",
                    "filename": record.get('_id', 'unknown'),
                    "text_snippet": snippet,
                    "quality_note": "Structured text, minimal formatting noise."
                })
                count += 1
    except Exception as e:
        print(f"Error reading Open-Patients: {e}")

    # 保存对比结果
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print(f"Comparison data saved to {output_file}")
    print("This file can be used to demonstrate data quality differences in the report.")

if __name__ == "__main__":
    main()
