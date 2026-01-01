import argparse
import os

from openai import AzureOpenAI
from langchain_community.vectorstores import Chroma
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
import httpx

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text

    # ---- Azure Keys ----
    api_key = os.getenv("OPENAI_API_KEY")
    endpoint = os.getenv("AZURE_END_POINT")
    api_version = os.getenv("API_VERSION")
    embedding_deployment = os.getenv("EMBEDDING_DEPLOYMENT")
    chat_deployment = os.getenv("DEPLOYMENT_MODEL")

    if not api_key or not endpoint:
        raise ValueError("Azure OpenAI environment variables not set.")

    # ---- Azure OpenAI SDK client ----
    client = AzureOpenAI(
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=api_version,
        http_client=httpx.Client(verify=False)   # remove this once cert issue fixed
    )

    # Test: list models
    # try:
    #     models = client.models.list()
    #     for m in models.data:
    #         print(m.id)
    # except Exception as e:
    #     print(f"Error listing models: {e}")

    # ---- Azure Embeddings ----
    embedding_function = AzureOpenAIEmbeddings(
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=api_version,
        deployment=embedding_deployment
    )

    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embedding_function,
    )

    # ---- Similarity Search ----
    results = db.similarity_search_with_relevance_scores(query_text, k=3)

    if len(results) == 0 or results[0][1] < 0.7:
        print("Unable to find matching results.")
        return

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _ in results])
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE).format(
        context=context_text,
        question=query_text
    )

    # ---- Azure Chat LLM ----
    model = AzureChatOpenAI(
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=api_version,
        deployment_name=chat_deployment,
        temperature=0,
    )

    # response_text = model.predict(prompt)
    response = model.invoke(prompt)
    response_text = response.content

    sources = [doc.metadata.get("source") for doc, _ in results]

    print(f"Response:\n{response_text}\n\nSources: {sources}")


if __name__ == "__main__":
    main()
