from pyvis.network import Network
import streamlit as st
def build_pyvis_html(triples, node_types, center=None, rels=None, max_neighbors=20, directed=True):
    nodes = set()
    edges = []
    if center:
        for x, r, y in triples:
            if x == center or y == center:
                if rels and r not in rels:
                    continue
                edges.append((x, r, y))
                nodes.add(x); nodes.add(y)
                if len(edges) >= max_neighbors:
                    break
    else:
        for x, r, y in triples[:max_neighbors]:
            if rels and r not in rels:
                continue
            edges.append((x, r, y))
            nodes.add(x); nodes.add(y)
    colors = {
        "Disease":"#e74c3c",
        "Anatomy":"#3498db",
        "Treatment":"#2ecc71",
        "Procedure":"#9b59b6",
        "Risk":"#f39c12",
        "Symptom":"#e67e22",
        "Outcome":"#16a085",
        "Entity":"#7f8c8d",
    }
    net = Network(height="640px", width="100%", bgcolor="#1e1e1e", font_color="#f5f5f5", directed=directed)
    net.toggle_physics(True)
    for n in sorted(nodes):
        t = node_types.get(n, "Entity")
        col = colors.get(t, "#7f8c8d")
        net.add_node(n, label=n, title=f"{n} ({t})", color=col, shape="dot")
    for x, r, y in edges:
        net.add_edge(x, y, label=r, title=r, color="#cccccc")
    return net.generate_html()
