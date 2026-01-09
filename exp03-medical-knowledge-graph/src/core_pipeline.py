import os
import torch
from models.entity_extractor import MedicalEntityExtractor
from utils.translation import translate_to_chinese
import re
import hashlib
import json

def init_models(model_name="Qwen/Qwen2.5-3B"):
    """
    初始化所有需要的模型
    
    参数:
        model_name: 模型名称
        
    返回:
        tuple: (extractor, model, tokenizer)
    """
    print(f"初始化模型: {model_name}")
    
    # 设置设备
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print("使用CUDA设备")
    else:
        device = torch.device('cpu')
        print("CUDA不可用，使用CPU设备")
    
    # 初始化实体提取器
    print("初始化实体提取器...")
    extractor = MedicalEntityExtractor(model_name=model_name, device=device)
    
    # 使用实体提取器的模型和tokenizer进行翻译
    model = extractor.model
    tokenizer = extractor.tokenizer
    
    print("模型初始化完成")
    return extractor, model, tokenizer

def process_documents(documents, extractor, model, tokenizer, source_name="unknown", limit=None):
    """
    处理文档列表：翻译 -> NER提取
    
    参数:
        documents: 文档字典列表
        extractor: 实体提取器实例
        model: 翻译用模型
        tokenizer: 翻译用分词器
        source_name: 数据源名称（用于日志）
        limit: 处理文档数量限制（用于测试）
        
    返回:
        list: 处理后的文档列表
    """
    processed_results = []
    total = len(documents)
    fast_view = os.getenv("FAST_VIEW") == "1"
    cache_dir = os.path.join("data", "cache")
    os.makedirs(cache_dir, exist_ok=True)
    
    if limit:
        documents = documents[:limit]
        print(f"[{source_name}] 限制处理前 {limit} 条文档")
    
    for i, doc in enumerate(documents):
        print(f"\n{'='*30}")
        print(f"[{source_name}] 处理进度: {i+1}/{len(documents)} (总数: {total})")
        
        # 统一获取文本内容
        # Open-Patients 使用 'description'
        # PDF/PubMed 使用 'text'
        text = doc.get("description", doc.get("text", ""))
        
        if not text:
            print("跳过空文档")
            continue
        print(f"原文片段: {text[:100]}..." if len(text) > 100 else f"原文: {text}")
        if fast_view:
            def rb(items, txt):
                found = []
                for kw in items:
                    if re.search(r'\b' + re.escape(kw) + r'\b', txt, flags=re.IGNORECASE):
                        found.append(kw)
                return found
            genes_list = ['EGFR','ALK','KRAS','TP53','ROS1','BRAF','MET','RET','HER2','ERBB2','PIK3CA','AKT1','NRAS','MAP2K1','NTRK1','NTRK2','NTRK3']
            drugs_list = ['Cisplatin','Gefitinib','Erlotinib','Osimertinib','Afatinib','Carboplatin','Paclitaxel']
            symptoms_list = ['cough','hemoptysis','chest pain','dyspnea','fever','fatigue']
            effects_list = ['survival','side effects','toxicity','response','progression-free survival']
            entities = {
                "genes": rb(genes_list, text),
                "drugs": rb(drugs_list, text),
                "symptoms": rb(symptoms_list, text),
                "effects": rb(effects_list, text),
            }
            # 快速模式下不进行翻译，直接使用原文
            translated = text
        else:
            # 优化流程：直接从原文提取实体（让大模型处理语言转换），不再全文翻译
            # 这能显著提高处理速度
            print("正在提取实体...")
            try:
                # 使用原文的hash作为缓存键
                h = hashlib.sha256(text.encode("utf-8")).hexdigest()
                epath = os.path.join(cache_dir, f"entities_direct_{h}.json")
                
                if os.path.exists(epath):
                    with open(epath, "r", encoding="utf-8") as ef:
                        entities = json.load(ef)
                else:
                    # 直接提取（提示词已更新为输出中文实体）
                    entities = extractor.extract_entities(text)
                    with open(epath, "w", encoding="utf-8") as ef:
                        json.dump(entities, ef, ensure_ascii=False)
                
                # 为了保持输出格式兼容，将translated字段设为原文
                # 或者如果必须要有中文摘要，这里可以留空，专注于图谱构建
                translated = text 
                
            except Exception as e:
                print(f"实体提取失败: {e}")
                entities = {}
                translated = text
            
        # 统计提取结果
        gene_count = len(entities.get('genes', []))
        drug_count = len(entities.get('drugs', []))
        symptom_count = len(entities.get('symptoms', []))
        effect_count = len(entities.get('effects', []))
        
        if any([gene_count, drug_count, symptom_count, effect_count]):
            print(f"提取成功: 基因({gene_count}), 药物({drug_count}), 症状({symptom_count}), 效果({effect_count})")
            
            # 构造结果对象
            processed_doc = {
                "original_id": doc.get("_id", doc.get("filename", f"{source_name}_{i}")),
                "source": source_name,
                "original_text": text[:200], # 只保存前200字符节省空间
                "translated_text": translated,
                **entities
            }
            processed_results.append(processed_doc)
        else:
            print("未提取到任何有效实体")
            
    return processed_results
