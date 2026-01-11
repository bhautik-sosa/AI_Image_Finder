"""
Configuration module for the AI Image Finder application.
Loads environment variables and provides application settings.
"""

from pydantic_settings import BaseSettings
from typing import List
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # OpenAI Configuration
    openai_api_key: str
    
    # Vector Database Configuration
    vector_db_type: str = "faiss"
    vector_db_path: str = "./vector_db"
    
    # Image Configuration
    image_folder_path: str = "./images"
    supported_formats: str = ".jpg,.jpeg,.png"
    
    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    
    # OpenAI Model Configuration
    vision_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"
    
    class Config:
        env_file = ".env"
        case_sensitive = False
    
    @property
    def supported_formats_list(self) -> List[str]:
        """Get list of supported image formats."""
        return [fmt.strip() for fmt in self.supported_formats.split(',')]


def get_settings() -> Settings:
    """Get application settings instance."""
    return Settings()
