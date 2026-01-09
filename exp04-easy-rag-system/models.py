import streamlit as st
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from modelscope import snapshot_download
import os

@st.cache_resource
def load_embedding_model(model_name):
    st.write(f"正在加载嵌入模型: {model_name}...")
    try:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        os.makedirs("./hf_cache", exist_ok=True)
        os.environ["HF_HOME"] = "./hf_cache"
        model = SentenceTransformer(model_name)
        st.success("嵌入模型已加载。")
        return model
    except Exception as e:
        st.warning("直接加载失败，尝试通过 ModelScope 下载后加载。")
        try:
            st.write("正在通过 ModelScope 下载嵌入模型，可能需要几分钟...")
            model_dir = snapshot_download(model_name)
            model = SentenceTransformer(model_dir)
            st.success("嵌入模型已通过 ModelScope 加载。")
            return model
        except Exception as e2:
            st.error(f"嵌入模型加载失败: {e2}")
            return None

@st.cache_resource
def load_generation_model(model_name):
    st.write(f"正在加载生成模型: {model_name}...")
    try:
        st.write("正在通过 ModelScope 下载生成模型，首次加载可能较慢...")
        model_dir = snapshot_download(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            trust_remote_code=True,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        st.success("生成模型与分词器已加载。")
        return model, tokenizer
    except Exception as e:
        st.error(f"生成模型加载失败: {e}")
        return None, None
