"""
semantic_gradio_dashboard.py
Final Semantic Version — Smart, Emotion-Aware, and Scalable (1000 Recommendations)
"""

import os
import traceback
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util

# Load environment variables
load_dotenv()

# -----------------------
# CONFIG
# -----------------------
DEBUG = False

# -----------------------
# Import dependencies
# -----------------------
try:
    import gradio as gr
except Exception:
    raise RuntimeError("Gradio is required. Install with: pip install gradio")

# -----------------------
# Load dataset
# -----------------------
if not os.path.exists("books_with_emotions.csv"):
    raise FileNotFoundError("books_with_emotions.csv not found!")

books = pd.read_csv("books_with_emotions.csv")

# Safe defaults
books["thumbnail"] = books.get("thumbnail", "cover-not-found.jpg").fillna("cover-not-found.jpg")
books["large_thumbnail"] = books["thumbnail"].apply(
    lambda x: x + "&fife=w800" if isinstance(x, str) and x != "cover-not-found.jpg" else x
)
books["isbn13"] = books.get("isbn13", books.index.astype(str))
for col in ("title", "authors", "description"):
    if col not in books.columns:
        books[col] = ""

# -----------------------
# Categories
# -----------------------
manual_categories = [
    "All", "Fiction", "Nonfiction", "Science Fiction", "Romance", "Mystery",
    "Thriller", "Fantasy", "Biography", "Self-Help", "Poetry", "History",
    "Children's Fiction", "Children's Nonfiction", "Young Adult", "Comics / Graphic Novels"
]

if "simple_categories" in books.columns:
    unique_cats = books["simple_categories"].dropna().unique().tolist()
    categories = ["All"] + sorted(list(set(unique_cats + manual_categories)))
    print("✅ Categories loaded successfully.")
else:
    categories = manual_categories
    print("⚠️ Using default categories list.")

# -----------------------
# Emotions (tones)
# -----------------------
tones = [
    "All", "Happy", "Sad", "Angry", "Fearful", "Surprising",
    "Romantic", "Inspiring", "Suspenseful"
]

tone_map = {
    "Happy": "joy",
    "Sad": "sadness",
    "Angry": "anger",
    "Fearful": "fear",
    "Surprising": "surprise",
    "Romantic": "love",
    "Inspiring": "trust",
    "Suspenseful": "anticipation"
}

# -----------------------
# Load semantic model
# -----------------------
print("🧠 Loading SentenceTransformer model (all-MiniLM-L6-v2)...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Precompute all book embeddings
print("🔍 Encoding book descriptions (this may take a few minutes for the first time)...")
book_texts = books["description"].fillna("").tolist()
book_embeddings = model.encode(book_texts, convert_to_tensor=True)
print("✅ Book embeddings ready!")

# -----------------------
# Recommendation Function
# -----------------------
def retrieve_semantic_recommendations(query, category=None, tone=None, final_top_k=1000):
    df = books.copy()

    if query.strip():
        query_embedding = model.encode(query, convert_to_tensor=True)
        cosine_scores = util.cos_sim(query_embedding, book_embeddings)[0].cpu().numpy()
        df["semantic_score"] = cosine_scores
    else:
        df["semantic_score"] = 0

    # Category filter
    if category and category != "All" and "simple_categories" in df.columns:
        df = df[df["simple_categories"].str.contains(category, case=False, na=False)]

    # Tone sorting & Semantic search sorting
    sort_by = []
    if query.strip():
        sort_by.append("semantic_score")
    if tone != "All" and tone in tone_map and tone_map[tone] in df.columns:
        sort_by.append(tone_map[tone])

    if sort_by:
        df = df.sort_values(by=sort_by, ascending=[False]*len(sort_by))
    elif not query.strip() and tone == "All":
        df = df.sample(frac=1, random_state=42)

    return df.head(final_top_k).reset_index(drop=True)

# -----------------------
# Format results for Gradio
# -----------------------
def recommend_books(query: str, category: str, tone: str):
    try:
        recommendations = retrieve_semantic_recommendations(query, category, tone)
    except Exception as e:
        print("ERROR:", e)
        traceback.print_exc()
        return []

    results = []
    for _, row in recommendations.iterrows():
        desc = str(row.get("description", ""))
        short_desc = " ".join(desc.split()[:40]) + "..." if desc else "No description available."
        authors = str(row.get("authors", "Unknown Author"))

        if ";" in authors:
            parts = authors.split(";")
            if len(parts) == 2:
                authors = f"{parts[0]} and {parts[1]}"
            elif len(parts) > 2:
                authors = f"{', '.join(parts[:-1])}, and {parts[-1]}"

        caption = f"📖 *{row.get('title', 'Unknown Title')}* by {authors}\n\n{short_desc}"
        results.append((row["large_thumbnail"], caption))
    return results

# -----------------------
# Gradio UI Design
# -----------------------
custom_css = """
h1 { text-align: center; font-size: 2.8rem !important; margin-bottom: 0.2rem !important; background: -webkit-linear-gradient(45deg, #8b5cf6, #3b82f6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
p.subtitle { text-align: center; font-size: 1.1rem; color: #64748b; margin-bottom: 2rem !important; }
.search-btn { font-weight: bold !important; font-size: 1.1rem !important; border-radius: 12px !important; transition: all 0.3s ease !important; }
.search-btn:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(139, 92, 246, 0.3) !important; }
"""

theme = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="indigo",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    block_border_width="1px",
    block_shadow="0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06)",
    button_primary_background_fill="linear-gradient(to right, #8b5cf6, #3b82f6)",
    button_primary_background_fill_hover="linear-gradient(to right, #7c3aed, #2563eb)",
    button_primary_text_color="white"
)

with gr.Blocks(css=custom_css, title="AI Book Recommender") as dashboard:
    gr.HTML("""
    <div>
        <h1>📚 AI Semantic Book Recommender</h1>
        <p class="subtitle">Discover your next favorite read using advanced AI and emotional intelligence.</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=5):
            user_query = gr.Textbox(
                label="💭 Describe what you’d like to read:",
                placeholder="e.g., A mystery about friendship and betrayal set in a small town...",
                lines=3
            )
        with gr.Column(scale=2):
            category_dropdown = gr.Dropdown(choices=categories, label="📑 Select Category", value="All")
            tone_dropdown = gr.Dropdown(choices=tones, label="🎭 Select Emotional Tone", value="All")
            
    with gr.Row():
        submit_button = gr.Button("🔍 Discover Books", variant="primary", elem_classes="search-btn")

    gr.Markdown("### ✨ Top Recommended Books For You")
    output = gr.Gallery(label="Top Recommendations", columns=4, height="auto", show_label=False, object_fit="contain")

    submit_button.click(fn=recommend_books, inputs=[user_query, category_dropdown, tone_dropdown], outputs=output)

# -----------------------
# Launch
# -----------------------
if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
    
    print("🚀 Launching Semantic Book Recommender Dashboard (1000 results)...")
    dashboard.launch(server_name="127.0.0.1", server_port=7860, theme=theme)
