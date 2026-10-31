import json
import torch
import streamlit as st
from transformers import T5Tokenizer, T5ForConditionalGeneration

MODEL_NAME = "r1char9/ruT5-base-pls"
EXAMPLES_PATH = "data/baseline_examples.json"

@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    return tokenizer, model, device

def simplify(text, tokenizer, model, device):
    inputs = tokenizer(text, return_tensors="pt", max_length=512, truncation=True).to(device)
    with torch.no_grad():
        ids = model.generate(
            **inputs,
            max_new_tokens=256,
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tokenizer.decode(ids[0], skip_special_tokens=True)

st.set_page_config(page_title="Переводчик с канцелярита — бейзлайн")
st.title("Переводчик с канцелярита")
st.caption("Baseline: r1char9/ruT5-base-pls")

tokenizer, model, device = load_model()

with open(EXAMPLES_PATH, "r", encoding="utf-8") as f:
    examples = json.load(f)

example_texts = [""] + [e["text"] for e in examples]
selected = st.selectbox("Или выберите готовый пример:", example_texts)

text = st.text_area("Введите канцелярский текст:", value=selected, height=150)

if st.button("Упростить") and text.strip():
    with st.spinner("Модель работает..."):
        result = simplify(text, tokenizer, model, device)
    st.subheader("Упрощённый вариант:")
    st.success(result)