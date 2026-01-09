import os
import csv
import json
from pyvis.network import Network
import argparse

def load_nodes(path):
    nodes = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nodes.append({"id": row["id"], "type": row["type"], "name": row["name"]})
    return nodes

def load_relationships(path):
    rels = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rels.append({"start_id": row["start_id"], "end_id": row["end_id"], "type": row["type"]})
    return rels

def type_color(t):
    mapping = {
        "Drug": "#ff8c00",
        "Gene": "#1e90ff",
        "Symptom": "#2ecc71",
        "Effect": "#8e44ad",
    }
    return mapping.get(t, "#999999")

def type_zh(t):
    mapping = {
        "Drug": "药物",
        "Gene": "基因",
        "Symptom": "症状",
        "Effect": "效果",
    }
    return mapping.get(t, t)

def rel_zh(r):
    mapping = {
        "TARGETS": "作用于",
        "CAUSES": "导致",
        "ASSOCIATED_WITH": "相关",
        "RELATED_TO": "共现",
    }
    return mapping.get(r, r)

def build_network(nodes, rels, title, outfile, group_map=None, default_group=None):
    net = Network(height="900px", width="100%", directed=True)
    net.barnes_hut()
    
    # 添加图例节点（不可见，仅用于确保颜色映射正确，或者依靠Pyvis的自动图例）
    # 这里我们修改策略：group 属性直接用于控制颜色（即 group=type）
    # 如果用户需要看 Source，我们在 title 中显示
    
    for n in nodes:
        # 优先使用实体类型作为 group，这样 Pyvis 会自动按类型着色并生成图例
        # 这是知识图谱最标准的展示方式
        node_group = n["type"] 
        
        # 获取源信息
        source_info = default_group
        if isinstance(group_map, dict):
            source_info = group_map.get(n["id"], default_group)
            
        # 构造详细的 tooltip
        tooltip = f"Type: {n['type']}\nName: {n['name']}\nSource: {source_info}"
        
        net.add_node(
            n["id"],
            label=f"{n['name']}", # 简化标签，只显示名字
            title=tooltip,
            shape="dot",
            size=20,
            group=node_group, # 按类型分组/着色
            color=type_color(n["type"]) # 显式指定颜色以防万一
        )
    for r in rels:
        net.add_edge(r["start_id"], r["end_id"], title=rel_zh(r["type"]), label=rel_zh(r["type"]))
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    net.write_html(outfile, open_browser=False, notebook=False)

def visualize_dir(input_dir, output_dir, name, group_label):
    nodes_path = os.path.join(input_dir, "nodes.csv")
    rels_path = os.path.join(input_dir, "relationships.csv")
    nodes = load_nodes(nodes_path)
    rels = load_relationships(rels_path)
    html_path = os.path.join(output_dir, f"{name}.html")
    build_network(nodes, rels, name, html_path, group_map=None, default_group=group_label)
    return html_path

def load_fused_source_map(json_path):
    source_map = {}
    if not os.path.exists(json_path):
        return source_map
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for doc in data:
            src = doc.get("source") or doc.get("source_type") or "Fused"
            for g in doc.get("genes", []):
                source_map[f"gene_{g}"] = src
            for d in doc.get("drugs", []):
                source_map[f"drug_{d}"] = src
            for s in doc.get("symptoms", []):
                source_map[f"symptom_{s}"] = src
            for e in doc.get("effects", []):
                source_map[f"effect_{e}"] = src
    except Exception:
        pass
    return source_map

def visualize_fused(input_dir, json_path, output_dir, name):
    nodes_path = os.path.join(input_dir, "nodes.csv")
    rels_path = os.path.join(input_dir, "relationships.csv")
    nodes = load_nodes(nodes_path)
    rels = load_relationships(rels_path)
    group_map = load_fused_source_map(json_path)
    html_path = os.path.join(output_dir, f"{name}.html")
    build_network(nodes, rels, name, html_path, group_map=group_map, default_group="Fused")
    return html_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--open_patients_dir", default=os.path.join("data", "processed_separate", "neo4j_open-patients"))
    parser.add_argument("--pubmed_dir", default=os.path.join("data", "processed_separate", "neo4j_pubmed"))
    parser.add_argument("--pdfs_dir", default=os.path.join("data", "processed_separate", "neo4j_pdfs"))
    parser.add_argument("--fused_dir", default=os.path.join("data", "processed_fused", "neo4j_import"))
    parser.add_argument("--fused_json", default=os.path.join("data", "processed_fused", "knowledge_graph_data.json"))
    parser.add_argument("--output_dir", default=os.path.join("data", "visualizations"))
    args = parser.parse_args()
    results = {}
    if os.path.exists(args.open_patients_dir):
        results["open_patients"] = visualize_dir(args.open_patients_dir, args.output_dir, "open_patients_view", "Open-Patients")
    if os.path.exists(args.pubmed_dir):
        results["pubmed"] = visualize_dir(args.pubmed_dir, args.output_dir, "pubmed_view", "PubMed")
    if os.path.exists(args.pdfs_dir):
        results["pdfs"] = visualize_dir(args.pdfs_dir, args.output_dir, "pdfs_view", "PDFs")
    if os.path.exists(args.fused_dir):
        results["fused"] = visualize_fused(args.fused_dir, args.fused_json, args.output_dir, "fused_view")
    print("生成完成:")
    for k, v in results.items():
        print(f"{k}: {os.path.abspath(v)}")

if __name__ == "__main__":
    main()
