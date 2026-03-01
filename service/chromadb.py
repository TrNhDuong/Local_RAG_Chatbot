from langchain_chroma import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

class ChromaDBService:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ChromaDBService, cls).__new__(cls)
            cls._instance.embeddings = FastEmbedEmbeddings(model_name="intfloat/multilingual-e5-large")
            cls._instance.vector_db = Chroma(
                persist_directory="./vector_db",
                embedding_function=cls._instance.embeddings
            )
        return cls._instance

    def add_documents(self, docs):
        ids = self.vector_db.add_documents(docs)
        return ids

    def get_db(self):
        return self.vector_db

    def query(self, query_text: str, k: int = 3):
        return self.vector_db.similarity_search(query_text, k=k)

    def delete_doc(self, doc_name: str):
        self.vector_db.delete(where={"source": doc_name})

    def get_all_docs(self):
        return self.vector_db.get()

    def list_documents(self):
        metadatas = self.vector_db.get()["metadatas"]
        unique_files = list(set([meta["source"] for meta in metadatas if "source" in meta]))
        return unique_files