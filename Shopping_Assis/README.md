# AI Shopping Assistant

A Streamlit-based shopping assistant built with LangChain-style prompt templates and Groq support.

## Features
- Search for products by text query (e.g. "oats")
- Upload an image and see the most similar product match
- Product details include price, ratings, and reviews
- Order confirmation flow with "Order confirmed." message
- Uses `langchain_core.prompts.prompt.PromptTemplate` and the `groq` package for LLM responses when `GROQ_API_KEY` is set

## Run
1. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Optionally set `GROQ_API_KEY` in your environment for richer AI replies.
