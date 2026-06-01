import os
import sqlite3
import io
import base64
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from groq import Groq
from langchain_core.prompts.prompt import PromptTemplate
from PIL import Image, ImageDraw, ImageFont
try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    pytesseract = None
    OCR_AVAILABLE = False

from setup_db import create_database, DB_PATH

DB_PATH = Path(DB_PATH)
IMAGE_DIR = Path("data") / "images"


def get_api_key() -> str:
    """Read the Groq API key from Streamlit secrets first, then fall back to environment variable."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "").strip()
        if key and key != "paste-your-api-key-here":
            return key
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip()


IMAGE_SIMILARITY_THRESHOLD = 0.55
CATEGORY_COLORS = {
    "honey": (237, 181, 100),
    "oil": (193, 133, 60),
    "nuts": (201, 151, 87),
    "seeds": (206, 153, 109),
    "grains": (174, 136, 73),
    "tea": (116, 170, 92),
    "coffee": (95, 63, 40),
    "snacks": (181, 131, 57),
    "dairy-alt": (147, 195, 192),
}

SYSTEM_PROMPT = """
You are an AI shopping assistant for a website. Use the product inventory and image match information to answer clearly. When a user asks about products, return the best matching product details. When a user uploads an image, describe the closest matching item from inventory.
If the user confirms an order, say "Order confirmed." Keep answers friendly, accurate, and focused on the matched product.
"""

AGENT_PROMPT = PromptTemplate(
    input_variables=["user_query", "product_summary", "image_summary", "order_prompt"],
    template="""
{system}

User request:
{user_query}

Product match details:
{product_summary}

Image match details:
{image_summary}

Order status:
{order_prompt}

Provide a short shopping assistant response.
""",
)


def initialize_database() -> None:
    if not DB_PATH.exists():
        create_database()


@st.cache_data(show_spinner=False)
def load_products() -> list[dict[str, Any]]:
    initialize_database()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    products = []
    rows = conn.execute(
        "SELECT id, name, category, price, description, is_organic FROM products ORDER BY category, name"
    ).fetchall()
    for row in rows:
        review_rows = conn.execute(
            "SELECT rating, reviewer_name AS user, review_text AS comment FROM reviews WHERE product_id = ?",
            (row["id"],),
        ).fetchall()
        reviews = [dict(review) for review in review_rows]
        rating = round(sum(review["rating"] for review in reviews) / len(reviews), 1) if reviews else 0.0
        products.append(
            {
                "id": row["id"],
                "name": row["name"],
                "category": row["category"],
                "price": row["price"],
                "description": row["description"],
                "is_organic": bool(row["is_organic"]),
                "rating": rating,
                "reviews": reviews,
                "image": f"product_{row['id']}.png",
            }
        )
    conn.close()
    return products


def save_order(product: dict[str, Any]) -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO orders (product_id, product_name, price) VALUES (?, ?, ?)",
        (product["id"], product["name"], product["price"]),
    )
    conn.commit()
    conn.close()


def save_order_items(cart_items: list[dict[str, Any]]) -> None:
    conn = sqlite3.connect(DB_PATH)
    for item in cart_items:
        for _ in range(item["quantity"]):
            conn.execute(
                "INSERT INTO orders (product_id, product_name, price) VALUES (?, ?, ?)",
                (item["id"], item["name"], item["price"]),
            )
    conn.commit()
    conn.close()


def fetch_order_history(limit: int = 5) -> list[dict[str, Any]]:
    initialize_database()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT product_name, price, ordered_at FROM orders ORDER BY ordered_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    history = [dict(row) for row in rows]
    conn.close()
    return history


def ensure_sample_images(products: list[dict[str, Any]]) -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    for product in products:
        path = IMAGE_DIR / product["image"]
        if path.exists():
            continue
        color = CATEGORY_COLORS.get(product["category"], (120, 140, 180))
        image = Image.new("RGB", (640, 420), color=color)
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        title = product["name"]
        lines = []
        for part in title.split(" "):
            if not lines or len(lines[-1]) + len(part) <= 18:
                lines.append((lines.pop() + " " + part).strip() if lines else part)
            else:
                lines.append(part)
        y = 150
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            draw.text(((640 - width) / 2, y), line, fill="white", font=font)
            y += height + 8
        image.save(path)


def image_histogram(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((128, 128))
    data = np.array(image, dtype=np.float32) / 255.0
    hist = []
    for channel in range(3):
        channel_data = data[..., channel]
        hist_channel, _ = np.histogram(channel_data, bins=32, range=(0, 1), density=True)
        hist.append(hist_channel)
    return np.concatenate(hist)


def average_hash(image: Image.Image, size: int = 8) -> np.ndarray:
    img = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    arr = np.array(img, dtype=np.uint8)
    mean = arr.mean()
    return (arr > mean).astype(np.uint8)


def hamming_distance(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a.flatten() != b.flatten()))


def extract_image_text(image: Image.Image) -> str:
    if not OCR_AVAILABLE:
        return ""
    try:
        image = image.convert("RGB")
        text = pytesseract.image_to_string(image, lang="eng")
        return text.strip()
    except Exception:
        return ""


def find_similar_product_vision(upload: Image.Image, products: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str, str]:
    """AI agent that identifies the product in an image and searches inventory for a match.
    
    Returns a tuple of (matched_product_or_None, ai_description, status_message).
    """
    api_key = get_api_key()
    if not api_key:
        return None, "", "no_api_key"
    try:
        buffered = io.BytesIO()
        upload.convert("RGB").save(buffered, format="JPEG", quality=85)
        base64_image = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        client = Groq(api_key=api_key)
        
        # Build a product list summary for the agent to search against
        product_catalog = "\n".join(
            f"- ID:{p['id']} | {p['name']} | Category: {p['category']} | {p['description']}"
            for p in products
        )
        
        agent_prompt = f"""You are an expert AI shopping agent for a grocery/health food store.

Your task is to analyze the uploaded image and identify the food or grocery product shown in it.
Then, search the product catalog below and return the best matching product ID.

Product Catalog:
{product_catalog}

Instructions:
1. Look at the image carefully and identify the specific food product (e.g. "green tea bags", "raw honey jar", "coffee beans", "olive oil bottle", "mixed nuts", "oat milk carton").
2. Search the catalog and find the single best matching product.
3. If the image shows something completely unrelated to food/grocery (e.g. a phone, person, electronics, a car), respond with exactly: UNRELATED
4. If you find a match, respond in this exact format (nothing else):
   MATCH:<product_id>:<one-line description of what you see in the image>
5.Look at the image carfully and also the text present in the image, if any, to help identify the product. You can use the text to find keywords to search in the product catalog, Use visual features of the product as well to ensure an accurate match.   

Examples:
- MATCH:21:A packet of coffee and a coffee beans image on it 
- MATCH:3:A jar of honey with a yellow label
- MATCH:9:A Simple oil packet 

Respond now:"""
        
        completion = client.chat.completions.create(
            model="llama-3.2-11b-vision-preview",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                        },
                        {"type": "text", "text": agent_prompt}
                    ]
                }
            ],
            temperature=0.0,
            max_tokens=120,
        )
        
        response = completion.choices[0].message.content.strip()
        
        # Parse agent response
        if response.upper().startswith("UNRELATED"):
            return None, "", "unrelated"
        
        if response.upper().startswith("MATCH:"):
            remainder = response[len("MATCH:"):]
            colon_pos = remainder.find(":" )
            if colon_pos != -1:
                id_part = remainder[:colon_pos].strip()
                description = remainder[colon_pos + 1:].strip()
            else:
                id_part = remainder.strip()
                description = ""
            try:
                product_id = int(id_part)
                matched = next((p for p in products if p["id"] == product_id), None)
                if matched:
                    return matched, description, "matched"
            except ValueError:
                pass
        
        keywords = response.replace("MATCH", "").replace(":", " ").strip()
        if keywords:
            search_results = search_products_by_query(keywords, products, [], False)
            if search_results:
                return search_results[0], response, "keyword_matched"
        
        return None, response, "no_match"
        
    except Exception:
        return None, "", "error"


def find_similar_product(
    upload: Image.Image, products: list[dict[str, Any]], mode: str = "combined", hist_weight: float = 0.55, threshold: float = IMAGE_SIMILARITY_THRESHOLD
) -> dict[str, Any] | None:
    """Find the most similar product by combining histogram similarity and perceptual hash.

    We compute an HSV-style histogram (via RGB channels) and an average-hash (aHash).
    The final similarity score is a weighted combination of normalized histogram similarity
    and inverted Hamming distance from the aHash (both scaled to [0,1]).
    """
    upload_hist = image_histogram(upload)
    upload_ahash = average_hash(upload)

    best = None
    best_score = -1.0
    for product in products:
        product_image_path = IMAGE_DIR / product["image"]
        if not product_image_path.exists():
            continue
        try:
            with Image.open(product_image_path) as prod_img:
                prod_hist = image_histogram(prod_img)
                prod_ahash = average_hash(prod_img)

                hist_dist = np.linalg.norm(upload_hist - prod_hist)
                hist_sim = 1.0 / (1.0 + hist_dist)

                num_bits = prod_ahash.size
                ham = hamming_distance(upload_ahash, prod_ahash)
                hash_sim = 1.0 - (ham / float(num_bits))

                if mode == "hist_only":
                    score = hist_sim
                elif mode == "hash_only":
                    score = hash_sim
                else:
                    hw = float(hist_weight)
                    hw = max(0.0, min(1.0, hw))
                    score = hw * hist_sim + (1.0 - hw) * hash_sim
        except Exception:
            continue

        if score > best_score:
            best_score = score
            best = product

    if best_score < threshold:
        return None
    return best


def select_product_by_id(product_id: int) -> None:
    """Set the selected product id in session state (callback for buttons)."""
    st.session_state["selected_product_id"] = product_id


def filter_by_category(category: str) -> None:
    """Filter categories to a single category via session state (callback)."""
    st.session_state["selected_categories"] = [category]
    st.session_state["search_query"] = category


def search_products_by_query(query: str, products: list[dict[str, Any]], categories: list[str], organic_only: bool) -> list[dict[str, Any]]:
    query_lower = query.strip().lower()
    
    # If the user searches for a specific category (or part of it like "coffe", "tea"),
    # we ensure it's not filtered out by the active categories list.
    active_categories = list(categories) if categories else []
    if query_lower:
        all_categories = {p["category"] for p in products}
        for cat in all_categories:
            if cat in query_lower or query_lower in cat:
                if cat not in active_categories:
                    active_categories.append(cat)

    results = []
    for product in products:
        if active_categories and product["category"] not in active_categories:
            continue
        if organic_only and not product["is_organic"]:
            continue
        score = 0
        if not query_lower:
            score = 10
        else:
            if query_lower in product["name"].lower():
                score += 30
            if query_lower in product["description"].lower():
                score += 15
            if query_lower in product["category"].lower():
                score += 10
            for token in query_lower.split():
                if token in product["name"].lower():
                    score += 3
                if token in product["description"].lower():
                    score += 1
        if score > 0:
            results.append((score, product))
    results.sort(key=lambda item: item[0], reverse=True)
    return [product for _, product in results]


def format_product_details(product: dict[str, Any]) -> str:
    organic_label = "Organic" if product["is_organic"] else "Standard"
    reviews = "\n".join(
        [f"- {review['user']} ({review['rating']}★): {review['comment']}" for review in product["reviews"]]
    )
    return (
        f"Name: {product['name']}\n"
        f"Category: {product['category']}\n"
        f"Type: {organic_label}\n"
        f"Price: ${product['price']:.2f}\n"
        f"Rating: {product['rating']}★\n"
        f"Description: {product['description']}\n"
        f"Reviews:\n{reviews}"
    )


def build_groq_response(prompt_text: str) -> str:
    api_key = get_api_key()
    if not api_key:
        return (
            "I’m ready to answer your shopping question. Set GROQ_API_KEY in your environment "
            "to use Groq for richer conversational responses."
        )
    client = Groq(api_key=api_key)
    try:
        completion = client.chat.completions.create(
            model="qwen/qwen3-32b",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ],
            temperature=0.25,
            max_tokens=280,
        )
        choices = getattr(completion, "choices", None)
        if choices and len(choices) > 0:
            message = getattr(choices[0], "message", None)
            if message is not None:
                return getattr(message, "content", "") or ""
        return str(completion)
    except Exception as error:
        return f"[Groq fallback] Could not reach Groq API: {error}"


def fallback_answer(user_query: str, product_summary: str, image_summary: str, order_prompt: str) -> str:
    if order_prompt.lower().strip() == "yes":
        return "Order confirmed."
    if product_summary:
        return (
            f"I found a product for you:\n{product_summary}\n\n"
            "Would you like to order it?"
        )
    if image_summary:
        return (
            f"I matched your uploaded image to a product:\n{image_summary}\n\n"
            "Would you like to order it?"
        )
    return "I couldn’t find a matching product just yet. Use the search box or upload an image."


def build_assistant_response(user_query: str, product_summary: str, image_summary: str, order_prompt: str) -> str:
    prompt_text = AGENT_PROMPT.format(
        system=SYSTEM_PROMPT,
        user_query=user_query or "No explicit product query provided.",
        product_summary=product_summary or "No product matches were found.",
        image_summary=image_summary or "No image upload was provided.",
        order_prompt=order_prompt or "No order action requested.",
    )
    if get_api_key():
        return build_groq_response(prompt_text)
    return fallback_answer(user_query, product_summary, image_summary, order_prompt)


def render_product(product: dict[str, Any]) -> None:
    image_path = IMAGE_DIR / product["image"]
    col1, col2 = st.columns([1, 4])
    with col1:
        if image_path.exists():
            st.image(image_path, caption=product["name"], use_container_width=True)
        else:
            st.write("No image available")
    with col2:
        st.markdown(f"### {product['name']}")
        if product["is_organic"]:
            st.markdown("**Organic product** ✅")
        st.metric("Price", f"${product['price']:.2f}")
        st.metric("Rating", f"{product['rating']} ★")
        st.write(f"**Category:** {product['category']}")
        st.write(product["description"])
        with st.expander("Customer reviews"):
            for review in product["reviews"]:
                st.write(f"- **{review['user']}** ({review['rating']}★): {review['comment']}")


def main() -> None:
    st.set_page_config(page_title="AI Shopping Assistant", page_icon="🛒", layout="wide")
    st.title("AI Shopping Assistant")
    st.write(
        "A shopping assistant that helps you find products, matches image uploads, "
        "and confirms orders based on your selections."
    )

    products = load_products()
    ensure_sample_images(products)
    categories = sorted({product["category"] for product in products})

    # initialize session state defaults for interactive callbacks
    if "search_query" not in st.session_state:
        st.session_state["search_query"] = "oats"
    if "selected_categories" not in st.session_state:
        st.session_state["selected_categories"] = categories
    if "selected_product_id" not in st.session_state:
        st.session_state["selected_product_id"] = None

    with st.sidebar:
        st.header("Search & filters")
        
        query = st.text_input("Search products", value=st.session_state["search_query"], key="search_query")
        selected_categories = st.multiselect(
            "Category", options=categories, default=st.session_state["selected_categories"], key="selected_categories"
        )
        # Quick clickable category chips for easier filtering
        st.markdown("#### Quick filter")
        cat_cols = st.columns(3)
        for i, cat in enumerate(categories):
            with cat_cols[i % 3]:
                if st.button(cat, key=f"chip_{cat}", on_click=filter_by_category, args=(cat,)):
                    pass
        organic_only = st.checkbox("Only organic products", value=False, key="organic_only")
        uploaded_file = st.file_uploader("Upload a product image", type=["png", "jpg", "jpeg"], key="uploaded_file")
        st.markdown("---")
        st.subheader("Recent orders")
        orders = fetch_order_history()
        if orders:
            for order in orders:
                st.write(f"**{order['product_name']}** — ${order['price']:.2f}")
                st.caption(order["ordered_at"])
        else:
            st.write("No orders placed yet.")

    # Detect filter/search changes to reset explicit product selection
    current_filters = (query, tuple(selected_categories), organic_only, uploaded_file is not None)
    if "previous_filters" not in st.session_state:
        st.session_state["previous_filters"] = current_filters
    elif st.session_state["previous_filters"] != current_filters:
        st.session_state["selected_product_id"] = None
        st.session_state["previous_filters"] = current_filters

    filtered_products = search_products_by_query(query, products, selected_categories, organic_only)
    # prefer explicit selection from session state (clicking product buttons)
    selected_product = None
    sel_id = st.session_state.get("selected_product_id")
    if sel_id:
        for p in products:
            if p["id"] == sel_id:
                selected_product = p
                break
    if selected_product is None:
        selected_product = filtered_products[0] if filtered_products else None
    image_matched = None
    image_summary = ""
    product_summary = format_product_details(selected_product) if selected_product else ""

    if uploaded_file:
        try:
            uploaded_image = Image.open(uploaded_file)
            st.subheader("Uploaded image")
            st.image(uploaded_image, use_container_width=True)
            
            with st.spinner("🤖 Analyzing your image..."):
                api_key = get_api_key()
                
                if api_key:
                    image_matched, ai_description, status = find_similar_product_vision(uploaded_image, products)
                    
                    recognized_text = extract_image_text(uploaded_image)
                    if recognized_text:
                        st.markdown("**Recognized text from image:**")
                        st.write(recognized_text)
                        ocr_results = search_products_by_query(recognized_text, products, [], False)
                        if ocr_results:
                            ocr_product = ocr_results[0]
                            st.success(f"Text-based match: **{ocr_product['name']}**")
                            selected_product = ocr_product
                            st.session_state["selected_product_id"] = ocr_product["id"]
                        else:
                            st.warning("No product matching the recognized text was found.")

                    if status in ("matched", "keyword_matched"):
                        image_summary = format_product_details(image_matched)
                        if ai_description:
                            st.success(f"✅ Identified: **{ai_description}**")
                        st.info(f"Matched product: **{image_matched['name']}** ({image_matched['category'].title()})")
                        selected_product = image_matched
                        st.session_state["selected_product_id"] = image_matched["id"]
                    elif status == "unrelated":
                        st.warning("🔍 This image does not appear to be a grocery or food product available in our store.")
                    else:
                        image_matched = find_similar_product(
                            uploaded_image, products,
                            mode=st.session_state.get("match_mode", "combined"),
                            hist_weight=st.session_state.get("hist_weight", 0.55),
                        )
                        if image_matched:
                            image_summary = format_product_details(image_matched)
                            st.info(f"Matched product: **{image_matched['name']}**")
                            selected_product = image_matched
                            st.session_state["selected_product_id"] = image_matched["id"]
                        else:
                            st.warning("Could not find a matching product. Try a different image or use the search bar.")
                else:
                    recognized_text = extract_image_text(uploaded_image)
                    if recognized_text:
                        st.markdown("**Recognized text from image:**")
                        st.write(recognized_text)
                        ocr_results = search_products_by_query(recognized_text, products, [], False)
                        if ocr_results:
                            ocr_product = ocr_results[0]
                            st.success(f"Text-based match: **{ocr_product['name']}**")
                            selected_product = ocr_product
                            st.session_state["selected_product_id"] = ocr_product["id"]
                        else:
                            st.warning("No product matching the recognized text was found.")
                    elif OCR_AVAILABLE:
                        st.info("No readable text found in the image.")
                    else:
                        st.warning("OCR is unavailable. Install pytesseract and the Tesseract OCR engine to enable text recognition.")

                    image_matched = find_similar_product(
                        uploaded_image, products,
                        mode=st.session_state.get("match_mode", "combined"),
                        hist_weight=st.session_state.get("hist_weight", 0.55),
                    )
                    if image_matched:
                        image_summary = format_product_details(image_matched)
                        st.success(f"Matched product: **{image_matched['name']}**")
                        selected_product = image_matched
                        st.session_state["selected_product_id"] = image_matched["id"]
                    else:
                        st.warning("Could not find a matching product. Try a different image or use the search bar.")
        except Exception:
            st.error("Could not process the uploaded image. Please try a different file.")

    # widen left column so product image and details have room
    left, right = st.columns([6, 3])

    with left:
        if selected_product:
            st.subheader("Selected product")
            render_product(selected_product)
        elif query:
            st.info("No product matched your search. Try a different keyword or upload an image.")
        else:
            st.info("Search for products or upload an image to begin.")


def main() -> None:
    st.set_page_config(page_title="AI Shopping Assistant", page_icon="🛒", layout="wide")
    st.title("AI Shopping Assistant")
    st.write(
        "A shopping assistant that helps you find products, matches image uploads, "
        "and confirms orders based on your selections."
    )

    products = load_products()
    ensure_sample_images(products)
    categories = sorted({product["category"] for product in products})

    # initialize session state defaults for interactive callbacks
    if "search_query" not in st.session_state:
        st.session_state["search_query"] = "oats"
    if "selected_categories" not in st.session_state:
        st.session_state["selected_categories"] = categories
    if "selected_product_id" not in st.session_state:
        st.session_state["selected_product_id"] = None

    with st.sidebar:
        st.header("Search & filters")
        
        query = st.text_input("Search products", value=st.session_state["search_query"], key="search_query")
        selected_categories = st.multiselect(
            "Category", options=categories, default=st.session_state["selected_categories"], key="selected_categories"
        )
        # Quick clickable category chips for easier filtering
        st.markdown("#### Quick filter")
        cat_cols = st.columns(3)
        for i, cat in enumerate(categories):
            with cat_cols[i % 3]:
                if st.button(cat, key=f"chip_{cat}", on_click=filter_by_category, args=(cat,)):
                    pass
        organic_only = st.checkbox("Only organic products", value=False, key="organic_only")
        uploaded_file = st.file_uploader("Upload a product image", type=["png", "jpg", "jpeg"], key="uploaded_file")
        st.markdown("---")
        st.subheader("Recent orders")
        orders = fetch_order_history()
        if orders:
            for order in orders:
                st.write(f"**{order['product_name']}** — ${order['price']:.2f}")
                st.caption(order["ordered_at"])
        else:
            st.write("No orders placed yet.")

    # Detect filter/search changes to reset explicit product selection
    current_filters = (query, tuple(selected_categories), organic_only, uploaded_file is not None)
    if "previous_filters" not in st.session_state:
        st.session_state["previous_filters"] = current_filters
    elif st.session_state["previous_filters"] != current_filters:
        st.session_state["selected_product_id"] = None
        st.session_state["previous_filters"] = current_filters

    filtered_products = search_products_by_query(query, products, selected_categories, organic_only)
    # prefer explicit selection from session state (clicking product buttons)
    selected_product = None
    sel_id = st.session_state.get("selected_product_id")
    if sel_id:
        for p in products:
            if p["id"] == sel_id:
                selected_product = p
                break
    if selected_product is None:
        selected_product = filtered_products[0] if filtered_products else None
    image_matched = None
    image_summary = ""
    product_summary = format_product_details(selected_product) if selected_product else ""

    if uploaded_file:
        try:
            uploaded_image = Image.open(uploaded_file)
            st.subheader("Uploaded image")
            st.image(uploaded_image, use_container_width=True)
            
            with st.spinner("🤖 Analyzing your image..."):
                api_key = get_api_key()
                
                if api_key:
                    # Use the full AI vision agent
                    image_matched, ai_description, status = find_similar_product_vision(uploaded_image, products)
                    
                    recognized_text = extract_image_text(uploaded_image)
                    if recognized_text:
                        st.markdown("**Recognized text from image:**")
                        st.write(recognized_text)
                        ocr_results = search_products_by_query(recognized_text, products, [], False)
                        if ocr_results:
                            ocr_product = ocr_results[0]
                            st.success(f"Text-based match: **{ocr_product['name']}**")
                            selected_product = ocr_product
                            st.session_state["selected_product_id"] = ocr_product["id"]
                        else:
                            st.warning("No product matching the recognized text was found.")

                    if status in ("matched", "keyword_matched"):
                        image_summary = format_product_details(image_matched)
                        if ai_description:
                            st.success(f"✅ Identified: **{ai_description}**")
                        st.info(f"Matched product: **{image_matched['name']}** ({image_matched['category'].title()})")
                        selected_product = image_matched
                        st.session_state["selected_product_id"] = image_matched["id"]
                    elif status == "unrelated":
                        st.warning("🔍 This image does not appear to be a grocery or food product available in our store.")
                    else:
                        # no_match or error: fall back to local color/hash matching
                        image_matched = find_similar_product(
                            uploaded_image, products,
                            mode=st.session_state.get("match_mode", "combined"),
                            hist_weight=st.session_state.get("hist_weight", 0.55),
                        )
                        if image_matched:
                            image_summary = format_product_details(image_matched)
                            st.info(f"Matched product: **{image_matched['name']}**")
                            selected_product = image_matched
                            st.session_state["selected_product_id"] = image_matched["id"]
                        else:
                            st.warning("Could not find a matching product. Try a different image or use the search bar.")
                else:
                    recognized_text = extract_image_text(uploaded_image)
                    if recognized_text:
                        st.markdown("**Recognized text from image:**")
                        st.write(recognized_text)
                        ocr_results = search_products_by_query(recognized_text, products, [], False)
                        if ocr_results:
                            ocr_product = ocr_results[0]
                            st.success(f"Text-based match: **{ocr_product['name']}**")
                            selected_product = ocr_product
                            st.session_state["selected_product_id"] = ocr_product["id"]
                        else:
                            st.warning("No product matching the recognized text was found.")
                    elif OCR_AVAILABLE:
                        st.info("No readable text found in the image.")
                    else:
                        st.warning("OCR is unavailable. Install pytesseract and the Tesseract OCR engine to enable text recognition.")

                    # No API key configured — use local color/hash matching
                    image_matched = find_similar_product(
                        uploaded_image, products,
                        mode=st.session_state.get("match_mode", "combined"),
                        hist_weight=st.session_state.get("hist_weight", 0.55),
                    )
                    if image_matched:
                        image_summary = format_product_details(image_matched)
                        st.success(f"Matched product: **{image_matched['name']}**")
                        selected_product = image_matched
                        st.session_state["selected_product_id"] = image_matched["id"]
                    else:
                        st.warning("Could not find a matching product. Try a different image or use the search bar.")
        except Exception:
            st.error("Could not process the uploaded image. Please try a different file.")

    # widen left column so product image and details have room
    left, right = st.columns([6, 3])

    with left:
        if selected_product:
            st.subheader("Selected product")
            render_product(selected_product)
        elif query:
            st.info("No product matched your search. Try a different keyword or upload an image.")
        else:
            st.info("Search for products or upload an image to begin.")

        # Cart management
        if "cart" not in st.session_state:
            st.session_state["cart"] = []

        order_choice = "No"
        if selected_product:
            st.markdown("### Add to Cart")
            qty = st.number_input("Quantity", min_value=1, max_value=20, value=1, key=f"qty_{selected_product['id']}")
            if st.button("🛒 Add to Cart", key=f"add_cart_{selected_product['id']}"):
                cart = st.session_state["cart"]
                found = False
                for item in cart:
                    if item["id"] == selected_product["id"]:
                        item["quantity"] += qty
                        found = True
                        break
                if not found:
                    cart.append({
                        "id": selected_product["id"],
                        "name": selected_product["name"],
                        "price": selected_product["price"],
                        "quantity": qty
                    })
                st.session_state["cart"] = cart
                st.success(f"Added {qty}x {selected_product['name']} to cart!")
                st.rerun()

        # Handle feedback for assistant response when order is placed
        if "order_placed" in st.session_state and st.session_state["order_placed"]:
            order_choice = "Yes"
            st.session_state["order_placed"] = False

        response_text = build_assistant_response(query, product_summary, image_summary, order_choice)
        st.markdown("---")
        st.subheader("Assistant response")
        st.write(response_text)

    with right:
        # Shopping Cart Section
        st.subheader("🛒 Shopping Cart")
        if "cart" not in st.session_state:
            st.session_state["cart"] = []
            
        cart = st.session_state["cart"]
        if cart:
            total_price = 0.0
            for idx, item in enumerate(cart):
                col_item, col_remove = st.columns([4, 1])
                item_total = item["price"] * item["quantity"]
                total_price += item_total
                with col_item:
                    st.write(f"**{item['name']}** (x{item['quantity']}) — ${item_total:.2f}")
                with col_remove:
                    # Remove button for particular product
                    if st.button("❌", key=f"remove_{item['id']}_{idx}"):
                        cart.pop(idx)
                        st.session_state["cart"] = cart
                        st.rerun()
            st.write(f"### Total: ${total_price:.2f}")
            
            col_confirm, col_cancel = st.columns([1, 1])
            with col_confirm:
                if st.button("✅ Confirm Order", key="confirm_order"):
                    save_order_items(cart)
                    st.session_state["order_placed"] = True
                    st.session_state["last_order"] = ", ".join([f"{item['name']} x{item['quantity']}" for item in cart])
                    st.session_state["cart"] = []
                    st.success("Order confirmed!")
                    st.rerun()
            with col_cancel:
                if st.button("🗑️ Cancel Order", key="cancel_order"):
                    st.session_state["cart"] = []
                    st.warning("Order cancelled. Cart cleared.")
                    st.rerun()
        else:
            st.info("Your cart is empty.")

        st.markdown("---")

        # Recommended products (click to view)
        st.subheader("Recommended")
        
        # Base recommendations on the currently selected product's category
        recommended = []
        if selected_product:
            # Recommend other products from the same category
            same_cat_products = [p for p in products if p["category"] == selected_product["category"] and p["id"] != selected_product["id"]]
            recommended = sorted(same_cat_products, key=lambda p: p["rating"], reverse=True)[:3]
            
        # If we need more recommendations (or if no product is selected), fill from overall top-rated products
        if len(recommended) < 3:
            already_rec_ids = {p["id"] for p in recommended}
            if selected_product:
                already_rec_ids.add(selected_product["id"])
            overall_candidates = [p for p in products if p["id"] not in already_rec_ids]
            overall_recommended = sorted(overall_candidates, key=lambda p: p["rating"], reverse=True)
            recommended.extend(overall_recommended[:3 - len(recommended)])
        for rp in recommended:
            cols_rec = st.columns([1, 3])
            imgp = IMAGE_DIR / rp["image"]
            with cols_rec[0]:
                if imgp.exists():
                    st.image(imgp, use_container_width=True)
                else:
                    st.write(" ")
            with cols_rec[1]:
                st.button(rp["name"], key=f"rec_{rp['id']}", on_click=select_product_by_id, args=(rp["id"],))
        st.markdown("---")
        st.subheader("Matching products")
        if filtered_products:
            for product in filtered_products[:6]:
                with st.container():
                    cols = st.columns([1, 3])
                    img_path = IMAGE_DIR / product["image"]
                    with cols[0]:
                        if img_path.exists():
                            st.image(img_path, use_container_width=True)
                        else:
                            st.write("No image")
                    with cols[1]:
                        st.button(product["name"], key=f"view_{product['id']}", on_click=select_product_by_id, args=(product["id"],))
                        st.write(f"{product['category'].title()} • ${product['price']:.2f} • {product['rating']}★")
                        if product["is_organic"]:
                            st.caption("Organic")
                        # clickable category to filter
                        st.button(product["category"], key=f"cat_{product['id']}", on_click=filter_by_category, args=(product["category"],))
                        st.write(product["description"]) 
                    st.markdown("---")
        else:
            st.write("No matching products found.")

    if "last_order" in st.session_state:
        st.markdown(f"### ✅ Last confirmed order: {st.session_state['last_order']}")

    st.markdown("---")
    st.markdown("#### Database-backed inventory")
    st.write(f"Loaded {len(products)} products from SQLite database.")


if __name__ == "__main__":
    main()
