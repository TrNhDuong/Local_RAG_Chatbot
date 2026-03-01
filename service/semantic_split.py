from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

class SemanticSplitter:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SemanticSplitter, cls).__new__(cls)
            cls._instance.embeddings = FastEmbedEmbeddings(model_name="intfloat/multilingual-e5-large")
            cls._instance.semantic_splitter = SemanticChunker(cls._instance.embeddings)
        return cls._instance
    
    def split_text(self, text: str) -> list[str]:
        return self.semantic_splitter.split_text(text)