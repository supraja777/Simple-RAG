import os
from dotenv import load_dotenv

load_dotenv()

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from helper_functions import replace_t_with_space, EmbeddingProvider, get_langchain_embedding_provider, retrieve_context_per_question, show_context

#Encoding

def encode_pdf(path, chunk_size = 1000, chunk_overlap = 200):
    """
    Encodes a PDF book into a vector store using OpenAI embeddings

    Returns a FIASS vector store containing encoded book content
    """

    # Load PDF documents

    loader = PyPDFLoader(path)
    documents = loader.load()

    # Split documents into chunks

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        length_function = len
    )

    texts = text_splitter.split_documents(documents)
    cleaned_texts = replace_t_with_space(texts)

    embeddings = get_langchain_embedding_provider(EmbeddingProvider.HUGGING_FACE)

    vectorstore = FAISS.from_documents(cleaned_texts, embeddings)

    return vectorstore

path = "data/Understanding_Climate_Change.pdf"

chunks_vector_store = encode_pdf(path, chunk_size = 1000, chunk_overlap = 200)
chunks_query_retriever = chunks_vector_store.as_retriever(search_kwargs = {"k": 2})


test_query = "What is the main cause of climate change?"
context = retrieve_context_per_question(test_query, chunks_query_retriever)
show_context(context)
