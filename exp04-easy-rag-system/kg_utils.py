import re
from collections import Counter, defaultdict

def _extract_terms(text):
    tokens = re.findall(r"[A-Za-z][A-Za-z\\-]{3,}", text)
    tokens = [t.lower() for t in tokens]
    stop = {"the","and","with","from","that","this","into","over","under","have","has","used","such","also","may","used","some","most","more","very","much","many"}
    return [t for t in tokens if t not in stop]

_SYN = {
    "bcc": "basal cell carcinoma",
    "skin cancer": "basal cell carcinoma",
    "uv": "uv radiation",
}

_TYPE_HINTS = {
    "carcinoma": "Disease",
    "cancer": "Disease",
    "diabetes": "Disease",
    "cells": "Anatomy",
    "epidermis": "Anatomy",
    "lymph": "Anatomy",
    "therapy": "Treatment",
    "surgery": "Treatment",
    "biopsy": "Procedure",
    "systemic": "Treatment",
    "radiation": "Risk",
    "exposure": "Risk",
    "tanning": "Risk",
    "autoimmune": "Risk",
    "transplant": "Risk",
    "symptom": "Symptom",
    "patch": "Symptom",
    "bump": "Symptom",
    "recurrence": "Outcome",
}

_REL_PATTERNS = [
    (re.compile(r"(?P<x>.+?)\s+is\s+a\s+risk\s+factor\s+for\s+(?P<y>.+)", re.I), "risk_factor_for"),
    (re.compile(r"(?P<x>.+?)\s+increases\s+the\s+risk\s+of\s+(?P<y>.+)", re.I), "increases_risk_of"),
    (re.compile(r"(?P<x>.+?)\s+arises\s+from\s+(?P<y>.+)", re.I), "arises_from"),
    (re.compile(r"(?P<x>.+?)\s+presents\s+as\s+(?P<y>.+)", re.I), "presents_as"),
    (re.compile(r"(?P<x>.+?)\s+may\s+be\s+used\s+in\s+(?P<y>.+)", re.I), "used_in"),
    (re.compile(r"(?P<x>.+?)\s+is\s+used\s+for\s+(?P<y>.+)", re.I), "used_for"),
    (re.compile(r"(?P<x>.+?)\s+spreads\s+to\s+(?P<y>.+)", re.I), "spreads_to"),
    (re.compile(r"(?P<x>.+?)\s+occurs\s+in\s+(?P<y>.+)", re.I), "occurs_in"),
    (re.compile(r"(?P<x>.+?)\s+most\s+commonly\s+occurs\s+in\s+(?P<y>.+)", re.I), "occurs_in"),
]

def _norm(t):
    t = t.strip().lower()
    return _SYN.get(t, t)

def _guess_type(term):
    for k, v in _TYPE_HINTS.items():
        if k in term:
            return v
    return "Entity"

def _clean_entity(s):
    s = s.strip()
    s = re.sub(r"^[\W_]+|[\W_]+$", "", s)
    s = re.sub(r"\s{2,}", " ", s)
    return _norm(s)

def extract_triples_from_text(text, top_terms=None):
    triples = []
    sentences = re.split(r"[\\.!?\\n]+", text)
    for s in sentences:
        ss = s.strip()
        if not ss:
            continue
        for pat, rel in _REL_PATTERNS:
            m = pat.search(ss)
            if m:
                x = _clean_entity(m.group("x"))
                y = _clean_entity(m.group("y"))
                if top_terms and (x not in top_terms and y not in top_terms):
                    continue
                triples.append((x, rel, y))
    return triples

def build_triples_from_docs(docs, max_terms=30):
    texts = []
    for d in docs:
        t = d.get("content") or d.get("abstract") or ""
        texts.append(t)
    all_terms = []
    for t in texts:
        all_terms.extend(_extract_terms(t))
    if not all_terms:
        return [], {}
    top = set(w for w,_ in Counter(all_terms).most_common(max_terms))
    triples = []
    for t in texts:
        triples.extend(extract_triples_from_text(t, top_terms=top))
    node_types = {}
    for x, rel, y in triples:
        node_types[x] = _guess_type(x)
        node_types[y] = _guess_type(y)
    return triples, node_types

def build_graphviz_from_triples(triples, node_types, min_count=1):
    edge_counter = defaultdict(int)
    for x, rel, y in triples:
        edge_counter[(x, rel, y)] += 1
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
    dot = ["digraph G {", '  graph [rankdir="LR"];', '  node [shape=box, style="filled,rounded", fontname="Helvetica"];', '  edge [fontname="Helvetica"];']
    nodes = set()
    for (x, rel, y), c in edge_counter.items():
        if c < min_count:
            continue
        nodes.add(x); nodes.add(y)
    for n in sorted(nodes):
        t = node_types.get(n, "Entity")
        col = colors.get(t, "#7f8c8d")
        dot.append(f'  "{n}" [fillcolor="{col}", label="{n}\\n({t})"];')
    for (x, rel, y), c in edge_counter.items():
        if c < min_count:
            continue
        dot.append(f'  "{x}" -> "{y}" [label="{rel} ({c})"];')
    dot.append("}")
    return "\n".join(dot)

def build_graph_fallback(docs, max_terms=20):
    texts = []
    for d in docs:
        t = d.get("content") or d.get("abstract") or ""
        texts.append(t)
    all_terms = []
    for t in texts:
        all_terms.extend(_extract_terms(t))
    if not all_terms:
        return "graph G { label=\"No terms\"; }"
    top = [w for w,_ in Counter(all_terms).most_common(max_terms)]
    edges = defaultdict(int)
    for t in texts:
        sentences = re.split(r"[\\.!?\\n]+", t)
        for s in sentences:
            terms = [w for w in _extract_terms(s) if w in top]
            uniq = list(dict.fromkeys(terms))
            for i in range(len(uniq)):
                for j in range(i+1, len(uniq)):
                    a,b = uniq[i], uniq[j]
                    if a==b: continue
                    k = tuple(sorted((a,b)))
                    edges[k] += 1
    dot = ["graph G {", '  graph [rankdir="LR"];', '  node [shape=ellipse, fontname="Helvetica"];']
    for w in top:
        dot.append(f"  \"{w}\";")
    for (a,b),c in edges.items():
        if c>=1:
            dot.append(f"  \"{a}\" -- \"{b}\" [label=\"{c}\"];")
    dot.append("}")
    return "\n".join(dot)

def cooccurrence_triples(docs, max_terms=30):
    texts = []
    for d in docs:
        t = d.get("content") or d.get("abstract") or ""
        texts.append(t)
    all_terms = []
    for t in texts:
        all_terms.extend(_extract_terms(t))
    nodes = {}
    for w,_ in Counter(all_terms).most_common(max_terms):
        nodes[w] = "Entity"
    triples = []
    for t in texts:
        sentences = re.split(r"[\\.!?\\n]+", t)
        for s in sentences:
            terms = [w for w in _extract_terms(s) if w in nodes]
            uniq = list(dict.fromkeys(terms))
            for i in range(len(uniq)):
                for j in range(i+1, len(uniq)):
                    a,b = uniq[i], uniq[j]
                    if a==b: continue
                    triples.append((a, "co_occurs", b))
    return triples, nodes
