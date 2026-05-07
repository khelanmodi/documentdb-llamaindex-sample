# Azure DocumentDB + LlamaIndex — RAG Quickstart

A Jupyter notebook that builds a RAG pipeline on top of **Azure DocumentDB** (managed) or **Local DocumentDB** (Docker) using [LlamaIndex](https://docs.llamaindex.ai/).

It walks you through:

1. Connecting to DocumentDB
2. Loading sample data
3. Building a `VectorStoreIndex` with the [`AzureCosmosDBMongoDBVectorSearch`](https://pypi.org/project/llama-index-vector-stores-azurecosmosmongo/) vector store
4. Creating a **DiskANN** vector index via `cosmosSearch`
5. Running semantic search, metadata-filtered search, and a full RAG `RetrieverQueryEngine`

## Why a specific vector-store class?

LlamaIndex offers several MongoDB-compatible vector stores; some of them emit a `$vectorSearch` aggregation stage that **is not supported on Azure DocumentDB**. The notebook uses `AzureCosmosDBMongoDBVectorSearch`, which produces `$search` + `cosmosSearch` pipelines that DocumentDB executes natively.

## Run it

```bash
# 1. (recommended) create + activate a venv
python -m venv .venv
source .venv/Scripts/activate   # Git Bash on Windows
# .\.venv\Scripts\Activate.ps1  # PowerShell

# 2. install deps
pip install -r requirements.txt

# 3. configure connection + keys
cp .env.example .env
# edit .env to set DOCUMENTDB_URI and OPENAI_API_KEY

# 4. start Jupyter
jupyter notebook documentdb_llamaindex_quickstart.ipynb
```

> Don't have a DocumentDB cluster yet? Spin one up locally:
> ```
> docker run -d -p 10260:10260 ghcr.io/microsoft/documentdb/documentdb-local:latest
> ```
> Then set `DOCUMENTDB_URI=mongodb://localhost:10260/?tls=false` in `.env`.

## What's in this folder

| File | Purpose |
|---|---|
| `documentdb_llamaindex_quickstart.ipynb` | The notebook — run this. |
| `requirements.txt` | Python deps (LlamaIndex, the MongoDB-compatible vector store, OpenAI, PyMongo). |
| `.env.example` | Template for `DOCUMENTDB_URI` + OpenAI/Azure OpenAI keys. |
| `build_notebook.py` | Source of truth for the notebook — re-run it after edits. |

## Inspect your data

After running the notebook, install the [Azure DocumentDB VS Code extension](https://marketplace.visualstudio.com/items?itemName=ms-azuretools.vscode-documentdb) to browse the `llamaindex_db.documents` collection visually — embeddings, metadata, and all.
