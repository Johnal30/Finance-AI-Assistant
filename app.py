
# ==========================================
# FINANCE AI ASSISTANT
# Final AI Project - Fixed & Robust Version
# ==========================================

import re
import joblib
import torch
import gradio as gr

from pathlib import Path
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForQuestionAnswering

# ==========================================
# 1. LOAD SAVED MACHINE LEARNING MODELS
# ==========================================

PROJECT_DIR = Path("/content/drive/MyDrive/Finance-AI-Assistant")
MODEL_DIR = PROJECT_DIR / "models"

# Safely load the sentiment model and vectorizer using joblib
sentiment_model = joblib.load(MODEL_DIR / "sentiment_model.pkl")
tfidf = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")

print("Sentiment model loaded successfully!")

# ==========================================
# 2. LOAD GENERATIVE AI MODELS (DEPRECATION-SAFE)
# ===========================================

device = 0 if torch.cuda.is_available() else -1
print(f"Using device: {'GPU' if device == 0 else 'CPU'}")

# Setup Summarization Model
summarization_model_name = "sshleifer/distilbart-cnn-6-6"
summarization_tokenizer = AutoTokenizer.from_pretrained(summarization_model_name)
summarization_model = AutoModelForSeq2SeqLM.from_pretrained(summarization_model_name)

if device == 0:
    summarization_model = summarization_model.to("cuda")

# Setup Question Answering Model
qa_model_name = "deepset/minilm-uncased-squad2"
qa_tokenizer = AutoTokenizer.from_pretrained(qa_model_name)
qa_model_obj = AutoModelForQuestionAnswering.from_pretrained(qa_model_name)

if device == 0:
    qa_model_obj = qa_model_obj.to("cuda")

print("Generative AI models loaded successfully!")

# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ==========================================
# 4. KEYWORD EXTRACTION
# ==========================================

def extract_keywords(article):
    cleaned = clean_text(article)
    words = [
        word for word in cleaned.split()
        if word not in ENGLISH_STOP_WORDS
        and len(word) > 2
        and not word.isdigit()
    ]
    keywords = Counter(words).most_common(8)
    return [word for word, count in keywords]

# ==========================================
# 5. ARTICLE SUMMARIZATION
# ==========================================

def summarize_article(article):
    inputs = summarization_tokenizer([article[:3000]], max_length=1024, return_tensors="pt", truncation=True)
    if device == 0:
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    summary_ids = summarization_model.generate(
        inputs["input_ids"],
        num_beams=4,
        max_length=100,
        min_length=25,
        early_stopping=True
    )
    return summarization_tokenizer.batch_decode(summary_ids, skip_special_tokens=True)[0]

# ==========================================
# 6. FINANCIAL ARTICLE ANALYSIS
# ==========================================

def analyze_article(article):
    if not isinstance(article, str) or len(article.strip()) < 50:
        return (
            {},
            "Please enter an article containing at least 50 characters.",
            "No keywords available.",
            "N/A"
        )

    try:
        cleaned = clean_text(article)
        features = tfidf.transform([cleaned])

        prediction = sentiment_model.predict(features)[0]
        probabilities = sentiment_model.predict_proba(features)[0]

        sentiment_scores = {
            str(label).title(): float(score)
            for label, score in zip(sentiment_model.classes_, probabilities)
        }

        summary = summarize_article(article)
        keywords = extract_keywords(article)
        keyword_text = ", ".join(keywords)
        word_count = len(article.split())

        return (
            sentiment_scores,
            summary,
            keyword_text,
            f"{word_count} words"
        )
    except Exception as e:
        return (
            {},
            f"Analysis error: {str(e)}",
            "Unavailable",
            "Unavailable"
        )

# ==========================================
# 7. QUESTION ANSWERING
# ==========================================

def answer_question(article, question):
    if not isinstance(article, str) or len(article.strip()) < 50:
        return "Please enter a financial article first."
    if not isinstance(question, str) or not question.strip():
        return "Please enter a question."

    try:
        inputs = qa_tokenizer(question, article[:4000], return_tensors="pt")
        if device == 0:
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        with torch.no_grad():
            outputs = qa_model_obj(**inputs)

        answer_start_scores = outputs.start_logits
        answer_end_scores = outputs.end_logits

        answer_start = torch.argmax(answer_start_scores)
        answer_end = torch.argmax(answer_end_scores) + 1

        answer = qa_tokenizer.convert_tokens_to_string(
            qa_tokenizer.convert_ids_to_tokens(inputs["input_ids"][0][answer_start:answer_end])
        )

        if not answer.strip() or "[CLS]" in answer or "[SEP]" in answer:
            return "I could not find a reliable answer in the provided article."

        return answer

    except Exception as e:
        return f"Question answering error: {str(e)}"

# ==========================================
# 8. BUILD GRADIO APPLICATION
# ==========================================

with gr.Blocks(theme=gr.themes.Soft(), title="Finance AI Assistant") as demo:
    gr.Markdown(
        """
        # 📊 Finance AI Assistant
        ### AI-Powered Financial News Analysis
        Analyze financial news, understand sentiment, generate summaries, and ask questions about articles.
        """
    )
    gr.Markdown("---")
    gr.Markdown("## 📰 Financial News Article")

    article_input = gr.Textbox(
        label="Enter Financial News",
        placeholder="Paste your financial news article here...",
        lines=10
    )

    analyze_button = gr.Button("🔍 Analyze Article", variant="primary")

    gr.Markdown("## 📈 Analysis Results")
    with gr.Row():
        sentiment_output = gr.Label(label="Sentiment Classification", num_top_classes=3)
        length_output = gr.Textbox(label="Article Length", interactive=False)

    summary_output = gr.Textbox(label="AI-Generated Summary", lines=5, interactive=False)
    keywords_output = gr.Textbox(label="Important Financial Keywords", interactive=False)

    analyze_button.click(
        fn=analyze_article,
        inputs=article_input,
        outputs=[sentiment_output, summary_output, keywords_output, length_output]
    )

    gr.Markdown("---")
    gr.Markdown("## 💬 Ask Finance AI")

    question_input = gr.Textbox(
        label="Ask a question about the article",
        placeholder="Example: What caused the company's revenue to increase?"
    )
    question_button = gr.Button("Submit Question")
    answer_output = gr.Textbox(label="AI Answer", lines=4, interactive=False)

    question_button.click(
        fn=answer_question,
        inputs=[article_input, question_input],
        outputs=answer_output
    )

    gr.Markdown(
        """
        ---
        **Disclaimer:** This application provides educational financial news analysis only.
        This application does not provide financial or investment advice.
        """
    )

if __name__ == "__main__":
    print("Starting Finance AI Assistant...")
    demo.launch(share=True, debug=True)
