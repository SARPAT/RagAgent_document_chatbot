# RAG Agent – Document Chatbot

## Overview
This project implements a **Retrieval-Augmented Generation (RAG)**–based chatbot that allows users to query research documents, specifically **arXiv papers**.  
By combining semantic retrieval with large language models, the system produces accurate, context-aware responses grounded in the source documents.

The solution is built using **LangChain**, **NVIDIA AI Endpoints**, **FAISS**, and **Gradio**, offering an interactive and efficient document question-answering experience.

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

  The notebook securely reads the API key from Google Colab secrets:
  ```bash
  from google.colab import userdata
  from langchain_nvidia_ai_endpoints import ChatNVIDIA

  ChatNVIDIA.get_available_models(
  api_key=userdata.get("NVIDIA_API_KEY")  )



