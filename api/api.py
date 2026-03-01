from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from dotenv import load_dotenv

load_dotenv() # <--- Load the .env file globally

import tempfile
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from service.chromadb import ChromaDBService
from service.semantic_split import SemanticSplitter

app = FastAPI(title="Local Chatbot RAG")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

chroma_service = ChromaDBService()
semantic_splitter = SemanticSplitter()

@app.post("/doc/add")
async def add_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
    
    file_extension = os.path.splitext(file.filename)[1].lower()
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
        try:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {str(e)}")

    try:
        documents = []
        if file_extension == ".pdf":
            loader = PyPDFLoader(temp_file_path)
            documents = loader.load()
        elif file_extension in [".txt", ".md"]:
            loader = TextLoader(temp_file_path, encoding="utf-8")
            documents = loader.load()
        else:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported format {file_extension}. Only PDF, TXT or MD are supported."
            )

        # Extract text from the loaded documents
        full_text = "\n\n".join([doc.page_content for doc in documents])
        if not full_text.strip():
            raise HTTPException(status_code=400, detail="The uploaded document is empty or unreadable.")

        # Semantically split the text into chunks
        chunks = semantic_splitter.split_text(full_text)
        
        if not chunks:
            raise HTTPException(status_code=400, detail="Failed to split text into chunks.")

        # Convert chunks to Langchain Document objects with metadata
        docs_to_add = [Document(page_content=chunk, metadata={"source": file.filename}) for chunk in chunks]
        
        # Insert chunks into ChromaDB
        ids = chroma_service.add_documents(docs_to_add)
        
        return {
            "status": "success",
            "message": "File processed and added to ChromaDB",
            "file_name": file.filename,
            "chunks_created": len(chunks),
            "document_ids": ids
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")
    finally:
        # Always clean up the temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

@app.get("/health")
def health_check():
    return {"status": "API is running"}

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

class AskRequest(BaseModel):
    question: str

@app.post("/doc/ask")
def ask_document(request: AskRequest):
    question = request.question
    
    if not question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
        
    try:
        # 1. Query ChromaDB for relevant context
        results = chroma_service.query(question, k=3)
        context_texts = [doc.page_content for doc in results]
        context = "\n\n---\n\n".join(context_texts)
        
        # 2. Setup LLM (Using Local Ollama Model)
        # Ensure 'ollama run llama3.2' has been executed locally
        llm = ChatOllama(model="llama3.2", temperature=0)
        
        # 3. Create Prompt Template
        prompt_template = """
        You are a helpful and accurate assistant. Answer the user's question based ONLY on the following context.
        If the answer cannot be found in the context, politely say that you don't know the answer based on the provided documents.
        
        Context:
        {context}
        
        Question:
        {question}
        
        Answer:
        """
        prompt = ChatPromptTemplate.from_template(prompt_template)
        
        # 4. Create and run the chain
        chain = prompt | llm | StrOutputParser()
        answer = chain.invoke({
            "context": context,
            "question": question
        })
        
        return {
            "status": "success",
            "question": question,
            "answer": answer,
            "sources": [doc.metadata.get("source", "Unknown") for doc in results]
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")

@app.delete("/doc/delete")
def delete_document(doc_name: str):
    if not doc_name.strip():
        raise HTTPException(status_code=400, detail="Document name cannot be empty")
    try:
        chroma_service.delete_doc(doc_name)
        return {
            "status": "success",
            "message": "Document deleted successfully",
            "file_name": doc_name
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting document: {str(e)}")

@app.get("/doc/list")
def list_documents():
    try: 
        documents = chroma_service.list_documents()
        return {
            "status": "success",
            "documents": documents
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing documents: {str(e)}")