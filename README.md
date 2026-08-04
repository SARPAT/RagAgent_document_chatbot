# RAG Agent – Document Chatbot

## Overview
This project implements a **Retrieval-Augmented Generation (RAG)**–based chatbot that allows users to query research documents, specifically **arXiv papers**.  
By combining semantic retrieval with large language models, the system produces accurate, context-aware responses grounded in the source documents.

The solution is built using **LangChain**, **NVIDIA AI Endpoints**, **FAISS**, and **Gradio**, offering an interactive and efficient document question-answering experience.

---
#Live Link : https://huggingface.co/spaces/sarapatel/Arxiv_RAG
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



