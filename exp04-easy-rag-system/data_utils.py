import json
import streamlit as st
import os
import glob
from config import DATA_INCLUDE_KEYWORDS, DATA_EXCLUDE_KEYWORDS
from config import CHUNK_SIZE_CHARS, CHUNK_OVERLAP_CHARS
from preprocess import recursive_split, apply_overlap

def _chunk_text(text):
    chunks = recursive_split(text, max_chunk_chars=CHUNK_SIZE_CHARS)
    return apply_overlap(chunks, overlap_chars=CHUNK_OVERLAP_CHARS)

def load_data(filepath):
    try:
        if os.path.isdir(filepath):
            items = []
            files = []
            files.extend(glob.glob(os.path.join(filepath, "**", "*.json"), recursive=True))
            files.extend(glob.glob(os.path.join(filepath, "**", "*.txt"), recursive=True))
            files.extend(glob.glob(os.path.join(filepath, "**", "*.md"), recursive=True))
            def ok(name):
                n = name.lower()
                inc = DATA_INCLUDE_KEYWORDS or []
                exc = DATA_EXCLUDE_KEYWORDS or []
                if inc and not any(k.lower() in n for k in inc):
                    return False
                if exc and any(k.lower() in n for k in exc):
                    return False
                return True
            files = [fp for fp in files if ok(os.path.basename(fp))]
            for fp in files:
                name = os.path.basename(fp)
                if fp.lower().endswith(".json"):
                    try:
                        with open(fp, "r", encoding="utf-8") as f:
                            payload = json.load(f)
                        if isinstance(payload, list):
                            for i, item in enumerate(payload):
                                if isinstance(item, dict):
                                    title = item.get("title") or item.get("corpus_name") or f"{name}-{i}"
                                    text = (
                                        item.get("abstract")
                                        or item.get("content")
                                        or item.get("text")
                                        or item.get("body")
                                        or item.get("context")
                                        or ""
                                    )
                                else:
                                    title = f"{name}-{i}"
                                    text = str(item)
                                if text:
                                    for j, ch in enumerate(_chunk_text(text)):
                                        items.append({"title": f"{title}-{j}", "abstract": ch, "source_file": name})
                        elif isinstance(payload, dict):
                            title = payload.get("title") or payload.get("corpus_name") or name
                            text = (
                                payload.get("abstract")
                                or payload.get("content")
                                or payload.get("text")
                                or payload.get("body")
                                or payload.get("context")
                                or ""
                            )
                            if text:
                                for j, ch in enumerate(_chunk_text(text)):
                                    items.append({"title": f"{title}-{j}", "abstract": ch, "source_file": name})
                    except Exception:
                        continue
                else:
                    try:
                        with open(fp, "r", encoding="utf-8") as f:
                            text = f.read()
                        if text.strip():
                            for j, ch in enumerate(_chunk_text(text)):
                                items.append({"title": f"{name}-{j}", "abstract": ch, "source_file": name})
                    except Exception:
                        continue
            st.write(f"Loaded {len(items)} articles from directory {filepath}")
            return items
        else:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            st.write(f"Loaded {len(data)} articles from {filepath}")
            return data
    except FileNotFoundError:
        st.error(f"Data file not found: {filepath}")
        return []
    except json.JSONDecodeError:
        st.error(f"Error decoding JSON from file: {filepath}")
        return []
    except Exception as e:
        st.error(f"An error occurred loading data: {e}")
        return [] 
