from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

print("Before embedding")

vec = embeddings.embed_query("Hello world")

print("Embedding length:", len(vec))
print("Success")