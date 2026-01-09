import streamlit as st
import torch
from config import MAX_NEW_TOKENS_GEN, TEMPERATURE, TOP_P, REPETITION_PENALTY

def analyze_query(query):
    q = query.strip()
    replacements = {
        "skin cancer": "basal cell carcinoma",
        "BCC": "basal cell carcinoma",
        "type 1 diabetes": "Type I diabetes",
        "type 2 diabetes": "Type II diabetes",
    }
    for k, v in replacements.items():
        q = q.replace(k, v)
    return q

def generate_answer(query, context_docs, gen_model, tokenizer, history=None):
    """Generates an answer using the LLM based on query and context."""
    if not context_docs:
        return "I couldn't find relevant documents to answer your question."
    if not gen_model or not tokenizer:
         st.error("Generation model or tokenizer not available.")
         return "Error: Generation components not loaded."

    refined_query = analyze_query(query)
    trimmed_docs = []
    for doc in context_docs:
        text = doc.get('content') or doc.get('abstract') or ''
        if len(text) > 1200:
            text = text[:1200]
        trimmed_docs.append(text)
    context = "\n\n---\n\n".join(trimmed_docs)
    history_lines = []
    if history:
        for h in history[-6:]:
            if h.get("role")=="user":
                history_lines.append(f"User: {h.get('content','')}")
            elif h.get("role")=="assistant":
                history_lines.append(f"Assistant: {h.get('content','')}")
    history_block = "\n".join(history_lines)

    prompt = f"""You are a medical assistant. Use conversation history to clarify intent. Answer based ONLY on the context. If not found, say so. Use concise medical terminology. Let's reason step by step focusing on facts.

Context Documents:
{context}

Conversation History:
{history_block}

User Question: {refined_query}

Answer:
"""
    try:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(gen_model.device)
        with torch.no_grad():
            outputs = gen_model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS_GEN,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
                pad_token_id=tokenizer.eos_token_id # Important for open-end generation
            )
        # Decode only the newly generated tokens, excluding the prompt
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        return response.strip()
    except Exception as e:
        st.error(f"Error during text generation: {e}")
        return "Sorry, I encountered an error while generating the answer." 
