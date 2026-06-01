from typing import Any

import streamlit as st

from matching import IMAGE_DIR


def select_product_by_id(product_id: int) -> None:
    """Set the selected product id in session state (callback for buttons)."""
    st.session_state["selected_product_id"] = product_id


def filter_by_category(category: str) -> None:
    """Filter categories to a single category via session state (callback)."""
    st.session_state["selected_categories"] = [category]
    st.session_state["search_query"] = category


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


__all__ = ["select_product_by_id", "filter_by_category", "render_product"]
