from vector import retriever

print("Before retrieval")

docs = retriever.invoke("pizza")

print("Retrieved:", len(docs))

for doc in docs:
    print(doc.page_content[:100])