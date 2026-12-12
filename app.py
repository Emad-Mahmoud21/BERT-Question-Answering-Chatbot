import streamlit as st
import torch
import numpy as np
from transformers import BertTokenizerFast, BertForQuestionAnswering

MODEL_PATH = "./qa-model"
MAX_LENGTH = 384

st.set_page_config(page_title="SQuAD QA Chatbot", page_icon="📜", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #FBF3E7;
    }
    .main-title {
        color: #4A3826;
        font-size: 2.3rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #7A5C3E;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .answer-card {
        background-color: #F0DFC8;
        border: 1px solid #D8B48A;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
    }
    .answer-card h4 {
        color: #6B4A2C;
        margin-bottom: 0.3rem;
    }
    .stat-box {
        background-color: #F0DFC8;
        border-radius: 10px;
        padding: 0.9rem;
        text-align: center;
        border: 1px solid #D8B48A;
    }
    .stat-number {
        font-size: 1.6rem;
        font-weight: 700;
        color: #6B4A2C;
    }
    .stat-label {
        font-size: 0.85rem;
        color: #7A5C3E;
    }
    div.stButton > button {
        background-color: #A47551;
        color: white;
        border-radius: 8px;
        border: none;
    }
    div.stButton > button:hover {
        background-color: #8B5E3C;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_PATH)
    model = BertForQuestionAnswering.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model


def predict_answer(tokenizer, model, question, context):
    inputs = tokenizer(
        question, context,
        return_tensors="pt",
        truncation="only_second",
        max_length=MAX_LENGTH,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    start_logits = outputs.start_logits[0].cpu().numpy()
    end_logits = outputs.end_logits[0].cpu().numpy()

    best_score = -np.inf
    best_start, best_end = 0, 0
    for start in np.argsort(start_logits)[-10:]:
        for end in np.argsort(end_logits)[-10:]:
            if end < start or end - start > 30:
                continue
            score = start_logits[start] + end_logits[end]
            if score > best_score:
                best_score = score
                best_start, best_end = start, end

    confidence = float(torch.softmax(torch.tensor([start_logits[best_start]]), dim=0)[0])
    tokens = inputs["input_ids"][0][best_start: best_end + 1]
    answer = tokenizer.decode(tokens, skip_special_tokens=True)
    return answer, confidence


st.markdown('<div class="main-title">📜 SQuAD Question Answering</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Paste a passage, ask a question about it, and the model finds the answer inside the text.</div>',
    unsafe_allow_html=True,
)

tokenizer, model = load_model()

if "history" not in st.session_state:
    st.session_state.history = []

col_stats1, col_stats2, col_stats3 = st.columns(3)
with col_stats1:
    st.markdown(
        f'<div class="stat-box"><div class="stat-number">{len(st.session_state.history)}</div>'
        f'<div class="stat-label">Questions Asked</div></div>',
        unsafe_allow_html=True,
    )
with col_stats2:
    avg_conf = (
        np.mean([h["confidence"] for h in st.session_state.history]) * 100
        if st.session_state.history else 0
    )
    st.markdown(
        f'<div class="stat-box"><div class="stat-number">{avg_conf:.0f}%</div>'
        f'<div class="stat-label">Average Confidence</div></div>',
        unsafe_allow_html=True,
    )
with col_stats3:
    st.markdown(
        f'<div class="stat-box"><div class="stat-number">BERT</div>'
        f'<div class="stat-label">Model Used</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

left_col, right_col = st.columns([1.3, 1])

with left_col:
    st.subheader("Ask a Question")
    context = st.text_area("Context", height=220, placeholder="Paste a paragraph here...")
    question = st.text_input("Question", placeholder="Ask something about the text above...")

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        ask = st.button("Get Answer", type="primary", use_container_width=True)
    with btn_col2:
        clear = st.button("Clear History", use_container_width=True)

    if clear:
        st.session_state.history = []

    if ask:
        if not context.strip() or not question.strip():
            st.warning("Please fill in both the context and the question.")
        else:
            with st.spinner("Thinking..."):
                answer, confidence = predict_answer(tokenizer, model, question, context)
            st.session_state.history.insert(0, {
                "question": question,
                "answer": answer,
                "confidence": confidence,
            })
            st.rerun()

with right_col:
    st.subheader("About")
    st.markdown(
        """
        <div class="answer-card">
        This assistant reads the passage you provide and locates the answer span
        directly inside it. It does not use outside knowledge — only what is written
        in the Context box.
        <br><br>
        <b>Tips:</b>
        <ul>
        <li>Keep the context focused on one topic.</li>
        <li>Ask direct, specific questions.</li>
        <li>Higher confidence usually means a clearer answer.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

if st.session_state.history:
    st.divider()
    st.subheader("Answer History")
    for item in st.session_state.history:
        st.markdown(
            f"""
            <div class="answer-card">
                <h4>Q: {item['question']}</h4>
                <p><b>A:</b> {item['answer']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(item["confidence"], 0.0), 1.0), text=f"Confidence: {item['confidence']*100:.1f}%")
