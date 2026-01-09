import re

def recursive_split(text, max_chunk_chars=800, separators=None):
    if separators is None:
        separators = [
            "\n\n", "\n", "。", "；", "！", "？", ". ", "; ", "! ", "? "
        ]
    if not text:
        return []
    if len(text) <= max_chunk_chars:
        return [text]
    for sep in separators:
        parts = text.split(sep)
        if len(parts) > 1:
            chunks = []
            buf = ""
            for p in parts:
                candidate = (buf + sep + p) if buf else p
                if len(candidate) <= max_chunk_chars:
                    buf = candidate
                else:
                    if buf:
                        chunks.append(buf.strip())
                    if len(p) <= max_chunk_chars:
                        buf = p
                    else:
                        chunks.extend(recursive_split(p, max_chunk_chars, separators))
                        buf = ""
            if buf:
                chunks.append(buf.strip())
            return [c for c in chunks if c]
    return [text[i:i+max_chunk_chars] for i in range(0, len(text), max_chunk_chars)]

def apply_overlap(chunks, overlap_chars=120):
    if overlap_chars <= 0 or not chunks:
        return chunks
    out = []
    prev_tail = ""
    for c in chunks:
        prefix = prev_tail[-overlap_chars:] if prev_tail else ""
        merged = (prefix + c) if prefix else c
        out.append(merged)
        prev_tail = c
    return out
