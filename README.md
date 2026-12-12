# 🤖 BERT Question-Answering Chatbot (SQuAD)

Fine-tuned **BERT** (Hugging Face Transformers, PyTorch) for **extractive question answering** on SQuAD: give it a paragraph and a question, it returns the answer span. Wrapped in a simple **Streamlit** chatbot.

## Highlights
- Tokenisation with offset mapping to map answers to token start/end positions
- Fine-tuning with loss-curve tracking
- **Joint span search** (best start + end together) instead of picking each independently → more sensible answers
- Start / end position accuracy ≈ **65%** on the held-out split

## Run
```bash
pip install -r requirements.txt
# train with the notebook, then put the saved model folder as ./qa-model next to app.py
streamlit run app.py
```
> The fine-tuned model (~435 MB) is not stored in the repo — re-create it with the notebook or host it on Hugging Face Hub.

## Tech
Python · PyTorch · Hugging Face Transformers · BERT · Streamlit

**Dataset:** [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/)

---
**Author:** Emad Mahmoud · [LinkedIn](https://www.linkedin.com/in/emad-mahmoud-09ab0a28a) · [GitHub](https://github.com/Emad-Mahmoud21)
