"""Database helpers for the shopping assistant.

This module provides the SQLite-backed inventory and order helpers used by
`app.py` so database logic is isolated from the UI and matching code.
"""
import sqlite3
from pathlib import Path
from typing import Any

import streamlit as st

from setup_db import create_database, DB_PATH

DB_PATH = Path(DB_PATH)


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

__all__ = ["load_products", "save_order", "save_order_items", "fetch_order_history"]
