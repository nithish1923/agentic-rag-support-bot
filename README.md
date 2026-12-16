# Customer Support RAG Assistant

A local-first Streamlit demo that answers customer-support questions from a text knowledge base. It uses sentence-transformer embeddings, a FAISS vector index, LangChain's retrieval QA chain, and a Hugging Face text-generation pipeline configured with Mistral 7B Instruct.

> **Architecture note:** The current implementation is a retrieval-augmented question-answering pipeline. Despite the repository's historical "agentic" name, it does not currently implement autonomous agents, tool planning, or multi-agent orchestration.

## Capabilities

- Retrieve relevant passages from a local support knowledge base.
- Ask questions through a Streamlit interface.
- Add additional TXT documents through the sidebar uploader.
- Persist the FAISS index locally in `faiss_index/`.
- Run embeddings and text generation using Hugging Face models rather than a hosted OpenAI API.

## Architecture

```text
sample_data/support_docs.txt
        |
        v
TextLoader -> RecursiveCharacterTextSplitter
        |
        v
HuggingFaceEmbeddings (all-MiniLM-L6-v2)
        |
        v
FAISS vector index <---- uploaded TXT documents
        |
        v
LangChain RetrievalQA
        |
        v
Hugging Face text-generation pipeline
(Mistral-7B-Instruct-v0.1)
        |
        v
Streamlit response
```

## Technology stack

- Python
- Streamlit
- LangChain and langchain-community
- FAISS CPU
- Sentence Transformers
- Hugging Face Transformers and PyTorch
- Mistral 7B Instruct

## Prerequisites

- Python version compatible with the installed versions of PyTorch and Transformers.
- Sufficient RAM and, preferably, a compatible GPU for loading the Mistral 7B model. CPU-only inference can be very slow and may require substantial memory.
- Internet access on first run to download model files from Hugging Face, unless the model is already cached locally.

## Run locally

1. Clone the repository:

   ```bash
   git clone https://github.com/nithish1923/agentic-rag-support-bot.git
   cd agentic-rag-support-bot
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   macOS / Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Ensure the starter knowledge base exists at `sample_data/support_docs.txt`. On the first run, the application reads this file to create the local FAISS index.

5. Launch Streamlit:

   ```bash
   streamlit run app.py
   ```

6. Ask a support question in the main panel. Use the sidebar to upload an additional TXT file and add its chunks to the local index.

## Repository structure

```text
.
├── app.py
├── requirements.txt
├── sample_data/
│   └── support_docs.txt
└── faiss_index/          # generated locally on first run
```

## Implementation details

- The initial corpus is split into chunks of 500 characters with 50 characters of overlap.
- The embedding model is `sentence-transformers/all-MiniLM-L6-v2`.
- The vector index is stored locally in `faiss_index/`.
- The generation pipeline loads `mistralai/Mistral-7B-Instruct-v0.1` with a maximum of 256 new tokens.
- Uploaded TXT files are decoded as UTF-8, split into chunks, and added to the existing FAISS index.

## Current limitations

- The app currently exposes a single retrieval QA chain, not an autonomous agent.
- The initial index is built from a local text file; there is no document-management interface for listing, deleting, or re-indexing individual sources.
- Uploaded documents are TXT only.
- The application does not currently include automated tests, authentication, multi-user isolation, or a production deployment configuration.
- Model quality and latency depend on local hardware and model configuration. Validate responses against source documents before using them in customer-facing workflows.

## Security and data handling

Use fictional or non-sensitive documents for demonstrations. Do not upload customer records, payment credentials, passwords, one-time passwords, or other secrets. Add authentication, access controls, retention policies and monitoring before exposing the application to real users.

## License

No license file is currently included. Add a license before redistributing or reusing this project.
