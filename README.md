# Pizza Review Q&A Assistant

This project is a small local question-answering app that reads restaurant review data from a CSV file, finds the most relevant reviews, and uses a local LLM to answer user questions in natural language.

## What this project does

The app lets you ask questions such as:

- What do customers say about the pizza taste?
- Is the service good or bad?
- Is delivery fast?
- Is the restaurant worth the price?
- Which reviews mention the crust or toppings?

It then searches the review dataset for the most relevant reviews and generates an answer based on them.

---

## Project flow

The full flow of the project is:

1. Load review data from a CSV file.
2. Convert each review row into a document.
3. Generate embeddings for each review using Ollama.
4. Save the embeddings and documents in a local cache file for reuse.
5. When the user asks a question:
   - generate an embedding for the question,
   - compare it with stored review embeddings,
   - select the most relevant reviews,
   - pass those reviews into the LLM,
   - return a natural-language answer.

---

## File structure

- main.py
  - Runs the chat loop.
  - Takes the user’s question as input.
  - Formats the retrieved reviews and sends them to the LLM.

- vector.py
  - Loads the CSV file.
  - Builds review documents.
  - Generates embeddings.
  - Creates a local retriever that finds relevant reviews.
  - Caches the embeddings for faster future runs.

- realistic_restaurant_reviews.csv
  - The review dataset used as the knowledge base.

- requirements.txt
  - Python dependencies needed for the project.

- db/restaurant_reviews_cache.pkl
  - Cached embeddings and documents created after the first run.

---

## How it works internally

### 1. Data loading
The app reads reviews from the CSV file. Each row contains fields such as:

- Title
- Date
- Rating
- Review

### 2. Document creation
Each review is converted into a structured document with:

- page content: title + review text
- metadata: title, date, rating

### 3. Embedding generation
The text of each review is converted into a numerical vector using an embedding model from Ollama.

### 4. Retrieval
When a question is asked:

- the question is embedded,
- similarity is calculated with review embeddings,
- the top matching reviews are selected.

### 5. Answer generation
The selected reviews are passed to the LLM along with the original question. The model produces a response based on those reviews.

---

## Architecture diagram

```mermaid
flowchart TD
    A[User asks question] --> B[main.py]
    B --> C[vector.py retriever]
    C --> D[Load review CSV]
    D --> E[Build review documents]
    E --> F[Generate embeddings with Ollama]
    F --> G[Cache embeddings/documents]
    G --> H[Find top matching reviews]
    H --> I[Format reviews for prompt]
    I --> J[LLM generates answer]
    J --> K[Display result to user]
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Make sure Ollama is available
This project uses local Ollama models:

- embedding model: mxbai-embed-large
- chat model: llama3.2

Make sure Ollama is installed and running locally.

### 3. Run the app

```bash
python main.py
```

---

## Example questions

You can ask things like:

- What is the best thing about this restaurant?
- Are customers happy with the pizza?
- Is the wait time a problem?
- What do people complain about most?
- Is the restaurant good for takeout?
- Is the price worth it?

---

## Notes

This version uses a simple local retrieval approach instead of a full vector database setup, which makes it easy to run locally and test quickly.

The main idea is:

- use reviews as the knowledge source,
- retrieve the most relevant ones,
- let the LLM summarize and answer from those reviews.

---

## Summary

This project is a lightweight local AI assistant for restaurant review analysis. It combines:

- data loading,
- semantic search,
- prompt construction,
- and LLM-based answer generation.

In short: it turns restaurant reviews into a question-answering system.
