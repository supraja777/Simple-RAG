from enum import Enum

def replace_t_with_space(list_of_documents):
    """
    Replaces all tab characters ('\t') with spaces in the page content of each document
    """

    for doc in list_of_documents:
        doc.page_content = doc.page_content.replace('\t', ' ') # replace tabs with spaces

    return list_of_documents



#Enum class representing different embedding providers
class EmbeddingProvider(Enum):
    OPENAI = "openai"
    COHERE = "cohere"
    AMAZON_BEDROCK = "bedrock"
    HUGGING_FACE = "huggingFace"

def get_langchain_embedding_provider(provider: EmbeddingProvider):
    if (provider == EmbeddingProvider.OPENAI):
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings()
    if (provider == EmbeddingProvider.HUGGING_FACE):
        from langchain.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLm-L6-v2")
    
def retrieve_context_per_question(question, chunks_query_retriever):
    docs = chunks_query_retriever.get_relevant_documents(question)

    context = [doc.page_content for doc in docs]

    return context

def show_context(context):
    """
    Display the contents of the provided context list
    """

    for i, c in enumerate(context):
        print(f"Context {i + 1} : ")
        print(c)
        print("\n")