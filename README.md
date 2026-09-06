# RAG Agent – Document Chatbot

## Overview 

## This Project has been upgraded to Production-level RAG via : https://github.com/SARPAT/Arxiv_agent ( prefer refer to this)

This project implements a **Retrieval-Augmented Generation (RAG)**–based chatbot that allows users to query research documents, specifically **arXiv papers**.  
By combining semantic retrieval with large language models, the system produces accurate, context-aware responses grounded in the source documents.

The solution is built using **LangChain**, **NVIDIA AI Endpoints**, **FAISS**, and **Gradio**, offering an interactive and efficient document question-answering experience.

---
#Live Link : https://huggingface.co/spaces/sarapatel/Research-Agent
---

## System Architecture
The chatbot follows a standard RAG pipeline:

1. Documents (PDFs or arXiv papers) are loaded and preprocessed.
2. Text is split into chunks and converted into vector embeddings.
3. Embeddings are stored in a FAISS vector database.
4. User queries retrieve the most relevant document chunks.
5. Retrieved context is passed to an NVIDIA-hosted LLM to generate grounded responses.

This architecture minimizes hallucinations and improves factual reliability.

---

## Features
- **Retrieval-Augmented Generation (RAG)** for document-grounded answers  
- **NVIDIA AI Integration** using `NVIDIAEmbeddings` and `ChatNVIDIA`  
- **FAISS Vector Store** for fast similarity search  
- **Interactive Chat Interface** powered by Gradio  
- **Research Paper Support** via arXiv loader  
- **PDF Processing** using PyMuPDF  

---

## Prerequisites
- Python **3.10 or higher**
- NVIDIA API Key

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/SARPAT/RagAgent_document_chatbot.git
2. Install required dependencies:
   ```bash
   pip install -r requirements.txt   

## Configuration: NVIDIA API Key

An NVIDIA API key is required to access embedding and language models.

## Obtain an API Key
Create an API key from the NVIDIA Build Portal:
https://build.nvidia.com/explore/discover

## Google Colab Setup

  1.The notebook securely reads the API key from Google Colab secrets:
  ```bash
     from google.colab import userdata
     from langchain_nvidia_ai_endpoints import ChatNVIDIA

     ChatNVIDIA.get_available_models(
     api_key=userdata.get("NVIDIA_API_KEY"))
  ```
---
Local Execution

 For local execution, set the environment variable:
 ```bash
     export NVIDIA_API_KEY="your_api_key_here"
```
---
Usage:
 1. Open the chatbot_RAG.ipynb notebook.
 2. Ensure the NVIDIA API key is properly configured.
 3. Run all cells to:

    Install dependencies

    Initialize embedding and LLM models

    Launch the Gradio interface 
 4. Upload documents or load research papers via arXiv.
 5. Interact with the chatbot through the Gradio UI.
---

Model Used:
1. Embedding Model: nvidia/nv-embed-v1
2. LLM: mistralai/mixtral-8x22b-instruct-v0.1
---
Dependencies:
 1. langchain

 2. langchain-nvidia-ai-endpoints

 3. gradio

 4. faiss-cpu

 5. pymupdf

 6. arxiv
 
 7. rich

 ## Exact Pipeline of Deployed project.
                     OFFLINE
                       │
                  7 arXiv papers
                       ↓
                  ArxivLoader
                       ↓
                 Text cleaning
                       ↓
              Recursive chunking
                 1000 / 100
                       ↓
                Filter < 200
                       ↓
             423 content chunks
                       +
              8 metadata chunks
                       ↓
                  431 chunks
                       ↓
                nv-embed-v1
                       ↓
              4096-dim vectors
                       ↓
                FAISS IndexFlatL2
                       │
                       │
                       ▼
                    ONLINE
                       │
                  User query
                       │
              ┌────────┴────────┐
              ↓                 ↓
       Document FAISS      Memory FAISS
          Top 8               Top 4
              ↓                 ↓
      LongContextReorder    Memory context
              │                 │
              └────────┬────────┘
                       ↓
                Prompt assembly
                       ↓
          Grounding instructions
                       +
                Retrieved context
                       +
               Conversation context
                       +
                 User question
                       ↓
                 Mixtral-8x7B
                       ↓
                   Streaming
                       ↓
                    Gradio


   ## Component Walkthrough

### 1. arXiv Document Loading

- **Purpose:** Load the research papers that form the knowledge base.
- **Input:** 7 arXiv research papers.
- **Tool/Component:** `ArxivLoader`
- **Output:** Extracted document text + document metadata.


---

### 2. Text Cleaning

- **Purpose:** Clean the extracted PDF text before creating chunks.
- **What to handle:** Extraction artifacts, unnecessary whitespace, formatting noise, etc.

---

### 3. Recursive Chunking

- **Purpose:** Break large documents into smaller retrieval units.
- **Tool:** `RecursiveCharacterTextSplitter`
- **Chunk size:** `1000` characters
- **Overlap:** `100` characters
- **Separators:** `["\n\n", "\n", ".", ";", ",", " "]`
- **Key point:** Recursive splitting tries more meaningful boundaries first and only moves to smaller separators when necessary.
- **Why:** Retrieve coherent passages instead of entire documents or arbitrary fragments.

---

### 4. Chunk Filtering

- **Purpose:** Remove very short chunks that are likely to be extraction noise.
- **Rule:** Keep chunks with more than `200` characters.
- **Trade-off:** A short chunk can still contain useful information, so this is a heuristic rather than a guaranteed rule.

---

### 5. Synthetic Chunks

- **Purpose:** Make corpus-level and document-metadata information retrievable.
- **Content:** 
  - `1` corpus-level metadata chunk
  - `7` paper-level metadata chunks
- **Result:**
  - `423` content chunks
  - `8` synthetic chunks
  - `431` total indexed chunks
- **Key point:** These are deliberately created retrieval targets for questions such as *“What papers are available?”*

---

### 6. Embeddings

- **Purpose:** Convert text chunks into numerical vectors that capture semantic relationships.
- **Model:** NVIDIA `nv-embed-v1`
- **Vector size:** `4096` dimensions
- **Applied to:**
  - Document chunks
  - User queries
- **Key point:** Documents and queries use the same embedding model so they are represented in the same vector space.

---

### 7. FAISS Vector Index

- **Purpose:** Efficiently search the document embeddings for vectors closest to the user's query.
- **Library:** FAISS
- **Index:** `IndexFlatL2`
- **Distance metric:** L2 / Euclidean distance
- **Retrieval:** Top `8` chunks
---

### 8. LongContextReorder

- **Purpose:** Change the positional order of the already-retrieved chunks before sending them to the LLM
- **Current implementation:** Uses the reorder permutation `[1, 3, 5, 7, 6, 4, 2, 0]` for 8 retrieved chunks.
- **Key point:** FAISS answers **“which 8?”**; `LongContextReorder` answers **“in what order should those 8 appear in the prompt?”**

---

### 9. Conversational Memory

- **Purpose:** Retrieve relevant information from previous turns of the conversation.
- **Architecture:** Separate FAISS index for conversation memory.
- **Retrieval:** Top `4` relevant memory entries.
- **Key point:** Semantic memory can retrieve older relevant turns instead of relying only on the most recent messages.


---

### 10. Prompt Construction

- **Purpose:** Assemble the information and instructions given to the generation model.
- **Contains:**
  - System instructions
  - Retrieved document context
  - Relevant conversation memory
  - Current user question
- **Grounding rules:**
  - Retrieved context is the primary source of truth.
  - General knowledge should be distinguished from document-grounded information.
  - General knowledge should not be attributed to the papers.
  - Citations should not be fabricated.
  - Provided a `Sources:` section.
- **Key point:** The prompt establishes the model's expected grounding and provenance behaviour.

---

### 11. Mixtral-8x7B-Instruct

- **Purpose:** Generate the final response using the retrieved evidence and instructions.
- **Model:** `Mixtral-8x7B-Instruct
---

### 12. Streaming

- **Purpose:** Display generated output progressively instead of waiting for the complete response.
- **Effect:** Improves perceived responsiveness and time-to-first-token.
- **Important distinction:** Streaming does not necessarily reduce total generation time.

---

### 13. Gradio

- **Purpose:** Provide the interactive chatbot interface.
- **Role:** UI layer connecting the user to the Python/RAG pipeline.
- **Features:** User input, chatbot response, and streamed generation.

## one major deployment fix
In the original notebook code, convstore was created once at module level:
```bash
 convstore = default_FAISS()
...
def save_memory_and_get_output(d, vstore):
    vstore.add_texts([...])
 ```
-If convstore stays a module-level global, every visitor's questions and answers get written into the same FAISS index. When visitor B asks a question, convstore.similarity_search() can retrieve chunks seeded by visitor A's conversation
fix : 
```bash
def make_convstore():
    return FAISS.from_texts(["This is the start of the conversation."], embedder)
 ```

```bash
with gr.Blocks() as demo:
    convstore_state = gr.State(make_convstore)
 ```    
gr.State is Gradio's per-browser-session store. make_convstore runs once when a new session opens, and that session's convstore_state object gets threaded through every callback as an explicit argument instead of being read off a shared global. Each visitor gets their own isolated FAISS index that lives for the duration of their session and is discarded when it ends.



