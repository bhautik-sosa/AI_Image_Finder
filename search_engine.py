"""
Semantic search engine for images.
Orchestrates image processing, embedding generation, and similarity search.
"""

from typing import List, Dict, Optional
from pathlib import Path

from image_processor import ImageProcessor
from vector_store import VectorStore
from config import get_settings


class ImageSemanticSearch:
    """Main class orchestrating the image semantic search system."""
    
    def __init__(self):
        """Initialize the semantic search engine."""
        self.settings = get_settings()
        self.image_processor = ImageProcessor()
        self.vector_store = VectorStore()
        self.is_indexed = False
    
    def index_images(self, folder_path: Optional[str] = None, force_rebuild: bool = False) -> Dict[str, any]:
        """
        Index all images in a folder.
        
        Args:
            folder_path: Path to folder containing images.
            force_rebuild: If True, rebuild index even if it exists.
        
        Returns:
            Dictionary with indexing results.
        """
        # Try to load existing index
        if not force_rebuild and self.vector_store.load_index():
            self.is_indexed = True
            stats = self.vector_store.get_index_stats()
            return {
                "status": "loaded",
                "message": "Loaded existing index",
                "image_count": stats.get("count", 0)
            }
        
        image_paths = self.image_processor.load_images_from_folder(folder_path)
        
        if not image_paths:
            return {
                "status": "error",
                "message": "No images found in folder",
                "image_count": 0
            }
        
        print(f"\n{'='*60}")
        print(f"Starting indexing process for {len(image_paths)} images...")
        print(f"{'='*60}\n")
        
        try:
            # Process images and generate descriptions
            image_data = self.image_processor.process_images_batch(image_paths)
            
            if not image_data:
                return {
                    "status": "error",
                    "message": "All images failed to process. Please check image formats and API key.",
                    "image_count": 0
                }
            
            print(f"\nSuccessfully processed {len(image_data)} out of {len(image_paths)} images")
            
            # Build vector index
            self.vector_store.build_index(image_data)
            
            self.vector_store.save_index()
            
            self.is_indexed = True
            
            print(f"\n{'='*60}")
            print(f"Indexing complete!")
            print(f"{'='*60}\n")
            
            return {
                "status": "success",
                "message": "Images indexed successfully",
                "image_count": len(image_data),
                "processed": len(image_data),
                "total": len(image_paths)
            }
        
        except Exception as e:
            print(f"\nError during indexing: {str(e)}")
            return {
                "status": "error",
                "message": f"Indexing failed: {str(e)}",
                "image_count": 0
            }
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, any]]:
        """
        Search for images using natural language query.
        
        Args:
            query: Natural language search query.
            top_k: Number of top results to return.
        
        Returns:
            List of search results with images and scores.
        """
        if not self.is_indexed:
            if not self.vector_store.load_index():
                return {
                    "status": "error",
                    "message": "No index found. Please index images first.",
                    "results": []
                }
            self.is_indexed = True
        
        print(f"\nSearching for: '{query}'")
        print(f"{'='*60}")
        
        # Perform similarity search
        results = self.vector_store.similarity_search(query, k=top_k)
        
        print(f"Found {len(results)} results\n")
        
        return results
    
    def get_status(self) -> Dict[str, any]:
        """
        Get status of the search engine.
        
        Returns:
            Dictionary with status information.
        """
        stats = self.vector_store.get_index_stats()
        
        return {
            "indexed": self.is_indexed,
            "vector_db_type": self.settings.vector_db_type,
            "image_folder": self.settings.image_folder_path,
            "stats": stats
        }


def main():
    """Main function to demonstrate the semantic search system."""
    print("="*60)
    print("AI Image Semantic Search System")
    print("="*60)
    
    search_engine = ImageSemanticSearch()
    
    print("\nStep 1: Indexing images...")
    result = search_engine.index_images()
    print(f"Status: {result['status']}")
    print(f"Message: {result['message']}")
    print(f"Images indexed: {result['image_count']}")
    
    if result['image_count'] == 0:
        print("\nNo images to search. Please add images to the 'images' folder.")
        return
    
    # Interactive search
    print("\n" + "="*60)
    print("Interactive Search Mode")
    print("="*60)
    print("Enter your search queries (or 'quit' to exit)")
    
    while True:
        query = input("\nSearch query: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Exiting...")
            break
        
        if not query:
            print("Please enter a valid query.")
            continue
        
        # Perform search
        results = search_engine.search(query, top_k=3)
        
        if not results:
            print("No results found.")
            continue
        
        for i, result in enumerate(results, 1):
            print(f"\n--- Result {i} ---")
            print(f"Image: {result['image_name']}")
            print(f"Similarity Score: {result['similarity_score']:.4f}")
            print(f"Path: {result['image_path']}")
            print(f"Description: {result['description'][:200]}...")


if __name__ == "__main__":
    main()
