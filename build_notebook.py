"""Generate the tutorial notebook. Run once: `python build_notebook.py`."""
import json
from pathlib import Path

cells = []

def md(*lines):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)})

def code(*lines):
    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": "\n".join(lines),
    })

md(
    "# Azure DocumentDB + LlamaIndex — RAG Quickstart",
    "",
    "This notebook builds a RAG pipeline on top of **Azure DocumentDB** (managed) or **Local DocumentDB** (Docker) using [LlamaIndex](https://docs.llamaindex.ai/).",
    "",
    "**You will:**",
    "1. Set up the environment.",
    "2. Load sample data about Azure DocumentDB.",
    "3. Embed it and store the vectors in DocumentDB.",
    "4. Create a **DiskANN** vector index with `cosmosSearch`.",
    "5. Run **semantic search**, **metadata-filtered search**, and a full **RAG** query engine.",
    "",
    "> **Vector store class:** we use [`AzureCosmosDBMongoDBVectorSearch`](https://pypi.org/project/llama-index-vector-stores-azurecosmosmongo/), which targets `$search` + `cosmosSearch` — the vector-search syntax supported by Azure DocumentDB. Other LlamaIndex vector stores that emit a `$vectorSearch` aggregation stage will not work against DocumentDB.",
)

md(
    "## 1. Install dependencies",
    "",
    "Uncomment and run the cell below the first time you open the notebook.",
)

code(
    "# %pip install --quiet --upgrade \\",
    "#     llama-index \\",
    "#     llama-index-vector-stores-azurecosmosmongo \\",
    "#     llama-index-llms-openai \\",
    "#     llama-index-embeddings-openai \\",
    "#     pymongo python-dotenv",
)

md(
    "## 2. Configure connection + API keys",
    "",
    "Either set environment variables in a `.env` file (see `.env.example`) or edit the cell below directly.",
    "",
    "**Connection string examples:**",
    "- Local DocumentDB (Docker): `mongodb://localhost:10260/?tls=false`",
    "- Azure-managed: `mongodb+srv://<user>:<pwd>@<cluster>.mongocluster.cosmos.azure.com/?tls=true&authMechanism=SCRAM-SHA-256&retrywrites=false`",
)

code(
    "import os",
    "from dotenv import load_dotenv",
    "load_dotenv()",
    "",
    "# Required",
    "os.environ.setdefault('OPENAI_API_KEY', '<your-openai-api-key>')",
    "DOCUMENTDB_URI = os.environ.get('DOCUMENTDB_URI', 'mongodb://localhost:27017/?retrywrites=false')",
    "",
    "DB_NAME = 'llamaindex_db'",
    "COLLECTION_NAME = 'documents'",
    "VECTOR_INDEX_NAME = 'vector-diskann'",
    "EMBEDDING_DIMS = 1536  # text-embedding-3-small",
    "",
    "print('DocumentDB host:', DOCUMENTDB_URI.split('@')[-1].split('/')[0])",
)

md(
    "## 3. Configure LlamaIndex settings",
    "",
    "Pick the **embedding model** and **LLM**. Defaults to OpenAI; an Azure OpenAI block is provided as a comment.",
)

code(
    "from llama_index.core.settings import Settings",
    "from llama_index.embeddings.openai import OpenAIEmbedding",
    "from llama_index.llms.openai import OpenAI",
    "",
    "Settings.embed_model = OpenAIEmbedding(model='text-embedding-3-small')",
    "Settings.llm = OpenAI(model='gpt-4o-mini')",
    "Settings.chunk_size = 256",
    "Settings.chunk_overlap = 20",
    "",
    "# --- Azure OpenAI alternative (uncomment to use) ---",
    "# from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding",
    "# from llama_index.llms.azure_openai import AzureOpenAI",
    "# Settings.embed_model = AzureOpenAIEmbedding(",
    "#     model='text-embedding-3-small',",
    "#     deployment_name=os.environ['AZURE_OPENAI_EMBEDDING_DEPLOYMENT'],",
    "#     api_key=os.environ['AZURE_OPENAI_API_KEY'],",
    "#     azure_endpoint=os.environ['AZURE_OPENAI_ENDPOINT'],",
    "#     api_version=os.environ['AZURE_OPENAI_API_VERSION'],",
    "# )",
    "# Settings.llm = AzureOpenAI(",
    "#     model='gpt-4o-mini',",
    "#     deployment_name=os.environ['AZURE_OPENAI_CHAT_DEPLOYMENT'],",
    "#     api_key=os.environ['AZURE_OPENAI_API_KEY'],",
    "#     azure_endpoint=os.environ['AZURE_OPENAI_ENDPOINT'],",
    "#     api_version=os.environ['AZURE_OPENAI_API_VERSION'],",
    "# )",
)

md(
    "## 4. Load sample data",
    "",
    "We're using a few short passages about Azure DocumentDB so the notebook is self-contained — no PDF download required. To run on your own data instead, point `SimpleDirectoryReader` at a folder of files (`.pdf`, `.txt`, `.md`, `.docx`, …):",
    "",
    "```python",
    "from llama_index.core import SimpleDirectoryReader",
    "documents = SimpleDirectoryReader(input_dir='./data').load_data()",
    "```",
)

code(
    "from llama_index.core import Document",
    "",
    "PASSAGES = [",
    "    {",
    "        'title': 'Azure DocumentDB overview',",
    "        'category': 'product',",
    "        'text': (",
    "            'Azure DocumentDB is a fully managed, MongoDB-compatible database '",
    "            'built on the open-source DocumentDB engine. It supports vector '",
    "            'search through the cosmosSearch operator and offers DiskANN, '",
    "            'HNSW, and IVF index types for similarity search.'",
    "        ),",
    "    },",
    "    {",
    "        'title': 'DiskANN vector index',",
    "        'category': 'vector-search',",
    "        'text': (",
    "            'DiskANN is the recommended vector index in Azure DocumentDB for '",
    "            'production workloads with hundreds of thousands of vectors. '",
    "            'Tune lBuild at index creation time and lSearch at query time to '",
    "            'trade off recall for latency.'",
    "        ),",
    "    },",
    "    {",
    "        'title': 'cosmosSearch query syntax',",
    "        'category': 'vector-search',",
    "        'text': (",
    "            'On Azure DocumentDB, kNN queries use the $search aggregation '",
    "            'stage with the cosmosSearch operator. You pass a vector field, '",
    "            'a query vector, and k. The $vectorSearch aggregation '",
    "            'stage is not supported.'",
    "        ),",
    "    },",
    "    {",
    "        'title': 'Connection best practices',",
    "        'category': 'ops',",
    "        'text': (",
    "            'Always reuse a single MongoClient instance per process when '",
    "            'connecting to Azure DocumentDB. Set retryWrites=false in your '",
    "            'connection string. Increase maxPoolSize for high-concurrency '",
    "            'workloads.'",
    "        ),",
    "    },",
    "    {",
    "        'title': 'High availability and DR',",
    "        'category': 'ops',",
    "        'text': (",
    "            'Azure DocumentDB provides 99.99% SLA with in-region HA enabled '",
    "            'and 99.995% SLA with cross-region active-passive replicas. '",
    "            'Plan your topology around RTO and RPO requirements.'",
    "        ),",
    "    },",
    "    {",
    "        'title': 'Local development',",
    "        'category': 'product',",
    "        'text': (",
    "            'You can run DocumentDB locally with Docker using the '",
    "            'ghcr.io/microsoft/documentdb/documentdb-local image on port '",
    "            '10260. The local engine matches the wire protocol of the '",
    "            'managed Azure DocumentDB service for dev/prod parity.'",
    "        ),",
    "    },",
    "]",
    "",
    "documents = [",
    "    Document(text=p['text'], metadata={'title': p['title'], 'category': p['category']})",
    "    for p in PASSAGES",
    "]",
    "print(f'Loaded {len(documents)} documents.')",
)

md(
    "## 5. Connect to DocumentDB and create the vector store",
    "",
    "We use [`AzureCosmosDBMongoDBVectorSearch`](https://pypi.org/project/llama-index-vector-stores-azurecosmosmongo/) — LlamaIndex's vector store for MongoDB-compatible clusters that produces `$search.cosmosSearch` aggregation pipelines under the hood, which Azure DocumentDB supports natively.",
)

code(
    "import pymongo",
    "from llama_index.core import StorageContext, VectorStoreIndex",
    "from llama_index.vector_stores.azurecosmosmongo import AzureCosmosDBMongoDBVectorSearch",
    "",
    "mongo_client = pymongo.MongoClient(DOCUMENTDB_URI, retryWrites=False, appname='llamaindex-sample')",
    "",
    "# Clean the collection so re-running the notebook starts fresh.",
    "mongo_client[DB_NAME][COLLECTION_NAME].delete_many({})",
    "",
    "vector_store = AzureCosmosDBMongoDBVectorSearch(",
    "    mongodb_client=mongo_client,",
    "    db_name=DB_NAME,",
    "    collection_name=COLLECTION_NAME,",
    "    index_name=VECTOR_INDEX_NAME,",
    "    embedding_key='embedding',",
    "    text_key='text',",
    ")",
    "",
    "storage_context = StorageContext.from_defaults(vector_store=vector_store)",
    "print('Vector store ready.')",
)

md(
    "## 6. Embed and write to DocumentDB",
    "",
    "`VectorStoreIndex.from_documents` chunks each document, embeds the chunks, and writes them to the collection.",
)

code(
    "vector_index = VectorStoreIndex.from_documents(",
    "    documents,",
    "    storage_context=storage_context,",
    "    show_progress=True,",
    ")",
    "",
    "count = mongo_client[DB_NAME][COLLECTION_NAME].count_documents({})",
    "print(f'Wrote {count} chunks to {DB_NAME}.{COLLECTION_NAME}.')",
)

md(
    "## 7. Create a DiskANN vector index",
    "",
    "LlamaIndex doesn't create the index for us — we do it directly via PyMongo using `cosmosSearchOptions`. **Idempotent**: running this cell again is safe.",
)

code(
    "coll = mongo_client[DB_NAME][COLLECTION_NAME]",
    "existing = {idx['name'] for idx in coll.list_indexes()}",
    "",
    "if VECTOR_INDEX_NAME in existing:",
    "    print(f\"Index '{VECTOR_INDEX_NAME}' already exists.\")",
    "else:",
    "    print(f\"Creating DiskANN index '{VECTOR_INDEX_NAME}'...\")",
    "    coll.create_index(",
    "        [('embedding', 'cosmosSearch')],",
    "        name=VECTOR_INDEX_NAME,",
    "        cosmosSearchOptions={",
    "            'kind': 'vector-diskann',",
    "            'dimensions': EMBEDDING_DIMS,",
    "            'similarity': 'COS',",
    "            'maxDegree': 32,",
    "            'lBuild': 50,",
    "        },",
    "    )",
    "    print('Index created.')",
)

md(
    "## 8. Semantic search",
    "",
    "Quick sanity check: retrieve the top-k passages for a natural-language query.",
)

code(
    "from llama_index.core.retrievers import VectorIndexRetriever",
    "",
    "retriever = VectorIndexRetriever(index=vector_index, similarity_top_k=3)",
    "",
    "for node in retriever.retrieve('Which vector index should I use in production?'):",
    "    print(f\"[{node.metadata.get('title')}] (score={node.score:.3f})\")",
    "    print(node.get_content().strip())",
    "    print('---')",
)

md(
    "## 9. Semantic search with metadata pre-filter",
    "",
    "Restrict retrieval to passages where `category == 'ops'` using LlamaIndex `MetadataFilters`. The vector store translates this into a `cosmosSearch.filter` clause.",
)

code(
    "from llama_index.core.vector_stores import (",
    "    ExactMatchFilter,",
    "    MetadataFilters,",
    ")",
    "",
    "filters = MetadataFilters(filters=[ExactMatchFilter(key='category', value='ops')])",
    "",
    "filtered_retriever = VectorIndexRetriever(",
    "    index=vector_index,",
    "    similarity_top_k=2,",
    "    filters=filters,",
    ")",
    "",
    "for node in filtered_retriever.retrieve('best practices for connecting to the database'):",
    "    print(f\"[{node.metadata.get('title')}] category={node.metadata.get('category')} score={node.score:.3f}\")",
    "    print(node.get_content().strip())",
    "    print('---')",
)

md(
    "## 10. RAG with `RetrieverQueryEngine`",
    "",
    "Combine retrieval + LLM into a single query engine. The LLM answers the question using only the retrieved passages.",
)

code(
    "from llama_index.core.query_engine import RetrieverQueryEngine",
    "",
    "query_engine = RetrieverQueryEngine.from_args(",
    "    retriever=VectorIndexRetriever(index=vector_index, similarity_top_k=3),",
    ")",
    "",
    "response = query_engine.query(",
    "    'I want to run DocumentDB locally for development. What image do I use and what port does it expose?'",
    ")",
    "",
    "print('ANSWER:')",
    "print(response)",
    "print()",
    "print('SOURCES:')",
    "for src in response.source_nodes:",
    "    print(f\" - {src.metadata.get('title')} (score={src.score:.3f})\")",
)

md(
    "## 11. (Optional) Inspect the raw vector documents",
    "",
    "Useful for debugging — confirms chunks landed in DocumentDB with embeddings + metadata.",
)

code(
    "doc = mongo_client[DB_NAME][COLLECTION_NAME].find_one()",
    "print('Top-level keys:', list(doc.keys()))",
    "print('Embedding length:', len(doc.get('embedding', [])))",
    "print('Metadata:', doc.get('metadata'))",
    "print('Text preview:', doc.get('text', '')[:120], '...')",
)

md(
    "## What's next?",
    "",
    "- **Browse your data:** install the [Azure DocumentDB VS Code extension](https://marketplace.visualstudio.com/items?itemName=ms-azuretools.vscode-documentdb) to inspect the `llamaindex_db.documents` collection visually.",
    "- **Bigger data:** swap the `PASSAGES` list for `SimpleDirectoryReader('./data').load_data()` and drop your PDFs / markdown / DOCX into `./data`.",
    "- **Hybrid search:** combine BM25 (`$search` text) with vector search via Reciprocal Rank Fusion — see the DocumentDB hybrid-search guide.",
    "- **Other LlamaIndex query engines:** `SubQuestionQueryEngine`, `RouterQueryEngine`, agents — they all work the same way once the vector store is wired up.",
    "",
    "**References**",
    "- LlamaIndex: <https://docs.llamaindex.ai>",
    "- `llama-index-vector-stores-azurecosmosmongo`: <https://pypi.org/project/llama-index-vector-stores-azurecosmosmongo/>",
    "- DocumentDB vector search: <https://learn.microsoft.com/azure/cosmos-db/mongodb/vcore/vector-search>",
    "- Local DocumentDB Docker image: `ghcr.io/microsoft/documentdb/documentdb-local`",
)

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "cells": [{**c, "id": f"cell-{i}"} for i, c in enumerate(cells)],
}

# Ensure each source is a list of strings (Jupyter convention) — but a single
# string is also valid; we keep strings for simplicity / smaller diffs.

out = Path(__file__).parent / "documentdb_llamaindex_quickstart.ipynb"
out.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {out} ({out.stat().st_size} bytes, {len(cells)} cells)")
