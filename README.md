# 📘 PDF Encoder & Retriever using FAISS + LangChain

This project encodes a PDF into vector embeddings using **LangChain**, **HuggingFace embeddings**, and **FAISS**, enabling fast semantic search and retrieval of relevant text chunks.

---

## 🚀 Features

* Load and process PDF files
* Clean and chunk text using `RecursiveCharacterTextSplitter`
* Generate embeddings using HuggingFace
* Store vectors in a FAISS index
* Retrieve context for any query
* Simple, modular, plug-and-play script

---

## 📦 Installation

```bash
pip install -r requirements.txt
```

---

## 📁 Project Structure

```
.
├── data/
│   └── Understanding_Climate_Change.pdf
├── helper_functions.py
├── main.py
└── README.md
```

---

## 🧠 How It Works

1. **Load PDF** using `PyPDFLoader`.
2. **Chunk text** into overlapping segments for better retrieval.
3. **Clean text** using your `replace_t_with_space()` helper.
4. **Generate embeddings** with HuggingFace.
5. **Store vectors** in a FAISS index.
6. **Query** the index and retrieve relevant chunks.

---

## 🧩 Code Overview

### Encode a PDF

```python
chunks_vector_store = encode_pdf(
    "data/Understanding_Climate_Change.pdf",
    chunk_size=1000,
    chunk_overlap=200
)
```

### Convert FAISS store to retriever

```python
chunks_query_retriever = chunks_vector_store.as_retriever(
    search_kwargs={"k": 2}
)
```

### Query

```python
test_query = "What is the main cause of climate change?"
context = retrieve_context_per_question(test_query, chunks_query_retriever)
show_context(context)
```

---

## 📥 Example Output

Given the question:

```
What is the main cause of climate change?
```

The retriever returns the most semantically relevant chunks from the PDF.

---

## ⚙️ Functions

### `encode_pdf(path, chunk_size, chunk_overlap)`

Encodes a PDF into a FAISS vector store using HuggingFace embeddings.

### `retrieve_context_per_question(query, retriever)`

Fetches relevant context chunks for a query.

### `show_context(context)`

Displays retrieved chunks.

---

✓ A version with badges
✓ A version with installation + usage GIFs
