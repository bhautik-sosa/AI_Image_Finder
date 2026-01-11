"""
Image ingestion and description generation module.
Uses OpenAI's vision model to generate detailed descriptions of images.
"""

import os
import base64
from pathlib import Path
from typing import List, Dict, Optional
from PIL import Image
import io

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from config import get_settings


class ImageProcessor:
    """Handles image ingestion and description generation using multimodal LLM."""
    
    def __init__(self):
        """Initialize the image processor with OpenAI vision model."""
        self.settings = get_settings()
        self.vision_model = ChatOpenAI(
            model="gpt-4o",
            api_key=self.settings.openai_api_key,
            max_tokens=500
        )
    
    def load_images_from_folder(self, folder_path: Optional[str] = None) -> List[str]:
        """
        Load all supported images from a folder.
        
        Args:
            folder_path: Path to the folder containing images.
                        If None, uses default from settings.
        
        Returns:
            List of image file paths.
        """
        folder = Path(folder_path or self.settings.image_folder_path)
        
        if not folder.exists():
            folder.mkdir(parents=True, exist_ok=True)
            print(f"Created folder: {folder}")
            return []
        
        image_paths = []
        supported_formats = self.settings.supported_formats_list
        
        for file_path in folder.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in supported_formats:
                image_paths.append(str(file_path.absolute()))
        
        print(f"Found {len(image_paths)} images in {folder}")
        return image_paths
    
    def encode_image_to_base64(self, image_path: str) -> str:
        """
        Encode an image to base64 string.
        
        Args:
            image_path: Path to the image file.
        
        Returns:
            Base64 encoded image string.
        """
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def generate_image_description(self, image_path: str) -> str:
        """
        Generate a detailed textual description of an image using OpenAI's vision model.
        
        Args:
            image_path: Path to the image file.
        
        Returns:
            Detailed description of the image.
        """
        try:
            # Encode image to base64
            base64_image = self.encode_image_to_base64(image_path)
            
            prompt = """Analyze this image in detail and provide a comprehensive description. 
            Include:
            - Main objects and their characteristics
            - People and their actions (if any)
            - Environment and setting
            - Colors, lighting, and atmosphere
            - Spatial relationships between objects
            - Any text visible in the image
            - Overall mood or theme
            
            Be specific and descriptive to enable accurate semantic search."""
            
            message = HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            )
            
            # Get description from vision model
            response = self.vision_model.invoke([message])
            description = response.content
            
            print(f"Generated description for {Path(image_path).name}")
            return description
            
        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            return f"Error generating description: {str(e)}"
    
    def process_images_batch(self, image_paths: List[str]) -> List[Dict[str, str]]:
        """
        Process a batch of images and generate descriptions.
        
        Args:
            image_paths: List of image file paths.
        
        Returns:
            List of dictionaries containing image_path and description.
        """
        results = []
        
        for idx, image_path in enumerate(image_paths, 1):
            print(f"Processing image {idx}/{len(image_paths)}: {Path(image_path).name}")
            
            description = self.generate_image_description(image_path)
            
            if description and not description.startswith("Error generating description"):
                results.append({
                    "image_path": image_path,
                    "image_description": description,
                    "image_name": Path(image_path).name
                })
            else:
                print(f"Skipping {Path(image_path).name} due to processing error")
        
        return results


if __name__ == "__main__":
    processor = ImageProcessor()
    images = processor.load_images_from_folder()
    
    if images:
        print(f"\nProcessing {len(images)} images...")
        results = processor.process_images_batch(images[:2])  # Test with first 2 images
        
        for result in results:
            print(f"\nImage: {result['image_name']}")
            print(f"Description: {result['image_description'][:200]}...")
    else:
        print("No images found. Please add images to the 'images' folder.")
