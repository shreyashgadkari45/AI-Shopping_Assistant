"""Vision, image generation and OCR helpers.

This module contains image utilities used by the app: generating sample
images for the DB-backed products, extracting text with OCR (if
available), and an AI-assisted vision matcher that uses Groq's vision
model as a best-effort matcher.
"""
import io
import base64
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, ImageDraw, ImageFont
try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    pytesseract = None
    OCR_AVAILABLE = False

from groq import Groq

from auth import get_api_key


IMAGE_DIR = Path("data") / "images"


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
            # Format is: MATCH:<product_id>:<description>
            # Split only on the first two colons so descriptions with colons are preserved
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
        
        # Fallback: try keyword search from the raw response
        keywords = response.replace("MATCH", "").replace(":", " ").strip()
        if keywords:
            from app import search_products_by_query

            search_results = search_products_by_query(keywords, products, [], False)
            if search_results:
                return search_results[0], response, "keyword_matched"
        
        return None, response, "no_match"
        
    except Exception:
        return None, "", "error"


__all__ = [
    "ensure_sample_images",
    "extract_image_text",
    "find_similar_product_vision",
    "IMAGE_DIR",
    "CATEGORY_COLORS",
]

