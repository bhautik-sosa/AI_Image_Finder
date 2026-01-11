"""
Vector database module for storing and retrieving image embeddings.
Supports FAISS and Chroma vector databases.
"""

import os
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS, Chroma
from langchain_core.documents import Document

from config import get_settings


class VectorStore:
    """Manages vector embeddings and similarity search for image descriptions."""
    
    def __init__(self, db_type: Optional[str] = None):
        """
        Initialize the vector store.
        
        Args:
            db_type: Type of vector database ('faiss' or 'chroma').
                    If None, uses default from settings.
        """
        self.settings = get_settings()
        self.db_type = db_type or self.settings.vector_db_type
        self.db_path = Path(self.settings.vector_db_path)
        
        self.embeddings = OpenAIEmbeddings(
            model=self.settings.embedding_model,
            api_key=self.settings.openai_api_key
        )
        
        self.vectorstore = None
        
        self.db_path.mkdir(parents=True, exist_ok=True)
    
    def create_documents_from_images(
        self, 
        image_data: List[Dict[str, str]]
    ) -> List[Document]:
        """
        Create LangChain documents from image data.
        
        Args:
            image_data: List of dicts with 'image_path', 'image_description', 'image_name'.
        
        Returns:
            List of Document objects.
        """
        documents = []
        
        for data in image_data:
            doc = Document(
                page_content=data["image_description"],
                metadata={
                    "image_path": data["image_path"],
                    "image_name": data["image_name"],
                    "source": "image_description"
                }
            )
            documents.append(doc)
        
        return documents
    
    def build_index(self, image_data: List[Dict[str, str]]) -> None:
        """
        Build vector index from image descriptions.
        
        Args:
            image_data: List of dicts with image information and descriptions.
        """
        print(f"Building {self.db_type.upper()} vector index...")
        
        documents = self.create_documents_from_images(image_data)
        
        if not documents:
            print("No documents to index!")
            return
        
        try:
            if self.db_type.lower() == "faiss":
                self.vectorstore = FAISS.from_documents(
                    documents=documents,
                    embedding=self.embeddings
                )
                print(f"FAISS index created with {len(documents)} documents")
                
            elif self.db_type.lower() == "chroma":
                persist_directory = str(self.db_path / "chroma")
                self.vectorstore = Chroma.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    persist_directory=persist_directory
                )
                print(f"Chroma index created with {len(documents)} documents")
            
            else:
                raise ValueError(f"Unsupported vector database type: {self.db_type}")
        
        except Exception as e:
            print(f"Error building vector index: {str(e)}")
            raise
    
    def save_index(self) -> None:
        """Save the vector index to disk."""
        if self.vectorstore is None:
            print("No vector store to save!")
            return
        
        if self.db_type.lower() == "faiss":
            index_path = self.db_path / "faiss_index"
            self.vectorstore.save_local(str(index_path))
            print(f"FAISS index saved to {index_path}")
            
        elif self.db_type.lower() == "chroma":
            # Chroma persists automatically if persist_directory is set
            print(f"Chroma index persisted to {self.db_path / 'chroma'}")
    
    def load_index(self) -> bool:
        """
        Load existing vector index from disk.
        
        Returns:
            True if index loaded successfully, False otherwise.
        """
        try:
            if self.db_type.lower() == "faiss":
                index_path = self.db_path / "faiss_index"
                if index_path.exists():
                    self.vectorstore = FAISS.load_local(
                        str(index_path),
                        self.embeddings,
                        # allow_dangerous_deserialization=True
                    )
                    print(f"FAISS index loaded from {index_path}")
                    return True
                    
            elif self.db_type.lower() == "chroma":
                persist_directory = str(self.db_path / "chroma")
                if Path(persist_directory).exists():
                    self.vectorstore = Chroma(
                        persist_directory=persist_directory,
                        embedding_function=self.embeddings
                    )
                    print(f"Chroma index loaded from {persist_directory}")
                    return True
            
            print("No existing index found")
            return False
            
        except Exception as e:
            print(f"Error loading index: {str(e)}")
            return False
    
    def similarity_search(
        self, 
        query: str, 
        k: int = 5
    ) -> List[Dict[str, any]]:
        """
        Perform similarity search for a query.
        
        Args:
            query: Natural language search query.
            k: Number of results to return.
        
        Returns:
            List of dictionaries with search results.
        """
        if self.vectorstore is None:
            print("Vector store not initialized! Please build or load an index first.")
            return []
        
        try:
            # Perform similarity search with scores
            results = self.vectorstore.similarity_search_with_score(query, k=k)
            
            search_results = []
            for doc, score in results:
                result = {
                    "image_path": doc.metadata.get("image_path", ""),
                    "image_name": doc.metadata.get("image_name", ""),
                    "description": doc.page_content,
                    "similarity_score": float(1 / (1 + score))  # Convert distance to similarity
                }
                search_results.append(result)
            
            return search_results
            
        except Exception as e:
            print(f"Error during similarity search: {str(e)}")
            return []
    
    def get_index_stats(self) -> Dict[str, any]:
        """
        Get statistics about the vector index.
        
        Returns:
            Dictionary with index statistics.
        """
        if self.vectorstore is None:
            return {"status": "not_initialized", "count": 0}
        
        try:
            if self.db_type.lower() == "faiss":
                return {
                    "status": "initialized",
                    "type": "faiss",
                    "count": self.vectorstore.index.ntotal
                }
            elif self.db_type.lower() == "chroma":
                return {
                    "status": "initialized",
                    "type": "chroma",
                    "count": len(self.vectorstore.get()["ids"])
                }
        except Exception as e:
            return {"status": "error", "error": str(e)}


if __name__ == "__main__":
    
    from image_processor import ImageProcessor
    
    processor = ImageProcessor()
    images = processor.load_images_from_folder()
    
    if images:
        print(f"Processing {len(images[:3])} images for testing...")
        image_data = processor.process_images_batch(images[:3])
        
        vector_store = VectorStore()
        vector_store.build_index(image_data)
        vector_store.save_index()

        query = "person riding bicycle"
        print(f"\nSearching for: '{query}'")
        results = vector_store.similarity_search(query, k=3)
        
        for i, result in enumerate(results, 1):
            print(f"\nResult {i}:")
            print(f"  Image: {result['image_name']}")
            print(f"  Score: {result['similarity_score']:.4f}")
            print(f"  Description: {result['description'][:150]}...")
    else:
        print("No images found for testing.")
