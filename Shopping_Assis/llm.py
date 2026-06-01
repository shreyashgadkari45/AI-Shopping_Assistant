"""LLM and assistant helpers.

Provides prompts and functions to build assistant responses using Groq
chat completions, with a local fallback when the API key is not present.
"""
from typing import Any

from groq import Groq
from langchain_core.prompts.prompt import PromptTemplate

from auth import get_api_key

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


__all__ = [
	"AGENT_PROMPT",
	"SYSTEM_PROMPT",
	"build_groq_response",
	"build_assistant_response",
	"fallback_answer",
	"format_product_details",
]

