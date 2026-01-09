import json
import os
import csv
from typing import Dict, List, Any

class DataProcessor:
    @staticmethod
    def load_json_data(file_path: str) -> List[Dict[str, Any]]:
        """
        从JSONL文件加载数据（每行一个JSON对象）
        
        参数:
            file_path: JSONL文件路径
            
        返回:
            List[Dict]: 加载的数据列表
        """
        data = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:  # 跳过空行
                        continue
                        
                    try:
                        item = json.loads(line)
                        data.append(item)
                    except json.JSONDecodeError as e:
                        print(f"第 {line_num} 行JSON解析失败: {str(e)}")
                        print(f"问题行内容: {line[:100]}...")
                        continue
                        
            if not data:
                print("没有找到有效的JSON数据")
                return []
            
            print(f"成功加载 {len(data)} 条数据")
            return data
            
        except Exception as e:
            print(f"加载JSONL文件失败: {str(e)}")
            return []
    
    @staticmethod
    def save_json_data(data: List[Dict[str, Any]], file_path: str) -> bool:
        """
        保存数据到JSON文件
        
        参数:
            data: 要保存的数据
            file_path: 保存路径
            
        返回:
            bool: 是否保存成功
        """
        try:
            # 确保目录存在
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            print(f"保存JSON文件失败: {str(e)}")
            return False
    
    @staticmethod
    def save_to_neo4j_format(data: List[Dict[str, Any]], output_dir: str) -> bool:
        """
        将数据保存为Neo4j兼容的CSV格式
        
        参数:
            data: 要保存的数据
            output_dir: 输出目录
            
        返回:
            bool: 是否保存成功
        """
        try:
            # 确保输出目录存在
            os.makedirs(output_dir, exist_ok=True)
            
            # 保存节点
            nodes_file = os.path.join(output_dir, 'nodes.csv')
            with open(nodes_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['id', 'type', 'name'])
                
                # 用于去重的集合
                seen_nodes = set()
                
                for article in data:
                    # 添加症状节点
                    for symptom in article.get('symptoms', []):
                        node_id = f"symptom_{symptom}"
                        if node_id not in seen_nodes:
                            writer.writerow([node_id, 'Symptom', symptom])
                            seen_nodes.add(node_id)
                    
                    # 添加基因节点
                    for gene in article.get('genes', []):
                        node_id = f"gene_{gene}"
                        if node_id not in seen_nodes:
                            writer.writerow([node_id, 'Gene', gene])
                            seen_nodes.add(node_id)
                    
                    # 添加效果节点
                    for effect in article.get('effects', []):
                        node_id = f"effect_{effect}"
                        if node_id not in seen_nodes:
                            writer.writerow([node_id, 'Effect', effect])
                            seen_nodes.add(node_id)
                    
                    # 添加药物节点
                    for drug in article.get('drugs', []):
                        node_id = f"drug_{drug}"
                        if node_id not in seen_nodes:
                            writer.writerow([node_id, 'Drug', drug])
                            seen_nodes.add(node_id)
            
            # 保存关系
            relationships_file = os.path.join(output_dir, 'relationships.csv')
            with open(relationships_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['start_id', 'end_id', 'type'])
                
                # 用于去重的集合
                seen_relationships = set()
                
                for article in data:
                    # Drug -> Gene (TARGETS)
                    for drug in article.get('drugs', []):
                        for gene in article.get('genes', []):
                            rel_id = f"drug_{drug}-gene_{gene}"
                            if rel_id not in seen_relationships:
                                writer.writerow([
                                    f"drug_{drug}",
                                    f"gene_{gene}",
                                    'TARGETS'
                                ])
                                seen_relationships.add(rel_id)

                    # Drug -> Effect (CAUSES)
                    for drug in article.get('drugs', []):
                        for effect in article.get('effects', []):
                            rel_id = f"drug_{drug}-effect_{effect}"
                            if rel_id not in seen_relationships:
                                writer.writerow([
                                    f"drug_{drug}",
                                    f"effect_{effect}",
                                    'CAUSES'
                                ])
                                seen_relationships.add(rel_id)

                    # Gene -> Symptom (ASSOCIATED_WITH)
                    for gene in article.get('genes', []):
                        for symptom in article.get('symptoms', []):
                            rel_id = f"gene_{gene}-symptom_{symptom}"
                            if rel_id not in seen_relationships:
                                writer.writerow([
                                    f"gene_{gene}",
                                    f"symptom_{symptom}",
                                    'ASSOCIATED_WITH'
                                ])
                                seen_relationships.add(rel_id)

                    # 兜底：其他两两组合如果需要保留RELATED_TO，可以在这里添加。
                    # 根据用户需求，这里主要实现上述三类关系。
                    # 我们可以保留一个通用的 RELATED_TO 作为其他共现的兜底，或者仅实现用户明确要求的。
                    # 用户原话："保留通用的 RELATED_TO 作为兜底策略。"
                    # 这里理解为：除了上述特定关系外，其他共现实体之间（如 Symptom-Effect, Gene-Effect 等）
                    # 或者如果上述关系覆盖不到的（虽然这里是全连接），可以用 RELATED_TO。
                    # 简单的兜底策略是：让所有不同类型的实体如果在同一篇文章出现，都建立 RELATED_TO，
                    # 但为了避免重复和冲突，通常只对未被上述规则覆盖的组合建立 RELATED_TO。
                    
                    # 这里实现一个简单的全连接 RELATED_TO 作为补充，但排除已建立的强关系类型
                    # 实体列表
                    entities = []
                    entities.extend([(f"symptom_{x}", "Symptom") for x in article.get('symptoms', [])])
                    entities.extend([(f"gene_{x}", "Gene") for x in article.get('genes', [])])
                    entities.extend([(f"effect_{x}", "Effect") for x in article.get('effects', [])])
                    entities.extend([(f"drug_{x}", "Drug") for x in article.get('drugs', [])])

                    for i in range(len(entities)):
                        for j in range(i + 1, len(entities)):
                            id1, type1 = entities[i]
                            id2, type2 = entities[j]
                            
                            # 排除同类型实体间的关系（除非有特定需求，这里暂不建立如同类型Symptom-Symptom的关系）
                            if type1 == type2:
                                continue

                            # 检查是否已经由特定规则覆盖
                            is_covered = False
                            if (type1 == 'Drug' and type2 == 'Gene') or (type1 == 'Gene' and type2 == 'Drug'):
                                is_covered = True # TARGETS
                            elif (type1 == 'Drug' and type2 == 'Effect') or (type1 == 'Effect' and type2 == 'Drug'):
                                is_covered = True # CAUSES
                            elif (type1 == 'Gene' and type2 == 'Symptom') or (type1 == 'Symptom' and type2 == 'Gene'):
                                is_covered = True # ASSOCIATED_WITH
                            
                            if not is_covered:
                                rel_id = f"{id1}-{id2}-RELATED_TO"
                                # 确保无向关系的唯一性 (简单处理：按字符串排序id)
                                sorted_ids = sorted([id1, id2])
                                unique_rel_key = f"{sorted_ids[0]}-{sorted_ids[1]}-RELATED_TO"
                                
                                if unique_rel_key not in seen_relationships:
                                    writer.writerow([
                                        id1,
                                        id2,
                                        'RELATED_TO'
                                    ])
                                    seen_relationships.add(unique_rel_key)
            
            return True
        except Exception as e:
            print(f"保存Neo4j格式文件失败: {str(e)}")
            return False 