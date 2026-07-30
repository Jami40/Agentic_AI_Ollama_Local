from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="llama3.2")

template = """
You are an exeprt in answering questions about a pizza restaurant

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model


def format_reviews(documents):
    return "\n\n".join(
        f"Title: {document.metadata.get('title', '')}\n"
        f"Date: {document.metadata.get('date', '')}\n"
        f"Rating: {document.metadata.get('rating', '')}\n"
        f"Review: {document.page_content}"
        for document in documents
    )


def run_chat():
    while True:
        print("\n\n-------------------------------")
        question = input("Ask your question (q to quit): ")
        print("\n\n")
        if question == "q":
            break

        reviews = format_reviews(retriever.invoke(question))
        result = chain.invoke({"reviews": reviews, "question": question})
        print(result)


if __name__ == "__main__":
    run_chat()