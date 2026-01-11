"""
FastAPI backend server for the AI Image Semantic Search system.
Provides REST API endpoints for indexing and searching images.
"""

import os
import base64
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, File, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel

from search_engine import ImageSemanticSearch
from config import get_settings
from dotenv import load_dotenv

load_dotenv()


# Initialize FastAPI app
app = FastAPI(
    title="AI Image Semantic Search API",
    description="Search images using natural language queries powered by LangChain and OpenAI",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

settings = get_settings()
search_engine = ImageSemanticSearch()

# Create images folder if it doesn't exist
images_folder = Path(settings.image_folder_path)
images_folder.mkdir(parents=True, exist_ok=True)


app.mount("/images", StaticFiles(directory=str(images_folder)), name="images")

# Serve frontend static files
frontend_folder = Path(__file__).parent / "frontend"
frontend_folder.mkdir(exist_ok=True)


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    threshold: float = 0.0 


class IndexRequest(BaseModel):
    force_rebuild: bool = False


class SearchResult(BaseModel):
    image_name: str
    image_url: str
    description: str
    similarity_score: float


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    count: int


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint - serves the frontend."""
    frontend_file = frontend_folder / "index.html"
    if frontend_file.exists():
        return FileResponse(str(frontend_file))
    return {"message": "AI Image Semantic Search API", "status": "running"}


@app.get("/api/status")
async def get_status():
    """Get the status of the search engine."""
    try:
        status = search_engine.get_status()
        return JSONResponse(content=status)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/index")
async def index_images(request: IndexRequest = None):
    """
    Index all images in the configured folder.
    
    Args:
        request: Optional IndexRequest with force_rebuild flag.
    """
    try:
        force_rebuild = request.force_rebuild if request else False
        result = search_engine.index_images(force_rebuild=force_rebuild)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/search", response_model=SearchResponse)
async def search_images(request: SearchRequest):
    """
    Search for images using a natural language query.
    
    Args:
        request: SearchRequest with query, optional top_k, and optional threshold.
    """
    try:
        if not request.query or not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        # Perform search
        results = search_engine.search(request.query, top_k=request.top_k)
        
       
        if isinstance(results, dict) and results.get('status') == 'error':
            raise HTTPException(status_code=400, detail=results.get('message', 'Search failed'))
        
        # Filter results based on similarity threshold
        filtered_results = []
        for result in results:
            if isinstance(result, dict) and result.get('similarity_score', 0) >= request.threshold:
                filtered_results.append(result)
        
        # Format results with image URLs
        formatted_results = []
        for result in filtered_results:
            
            image_path = Path(result['image_path'])
            image_url = f"/images/{image_path.name}"
            
            formatted_results.append(SearchResult(
                image_name=result['image_name'],
                image_url=image_url,
                description=result['description'],
                similarity_score=result['similarity_score']
            ))
        
        return SearchResponse(
            query=request.query,
            results=formatted_results,
            count=len(formatted_results)
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...)):
    """
    Upload a new image to the images folder.
    
    Args:
        file: Image file to upload.
    """
    try:
       
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        file_path = images_folder / file.filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        return JSONResponse(content={
            "status": "success",
            "message": f"Image {file.filename} uploaded successfully",
            "filename": file.filename
        })
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/images")
async def list_images():
    """List all images in the images folder."""
    try:
        image_files = []
        supported_formats = settings.supported_formats_list
        
        for file_path in images_folder.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in supported_formats:
                image_files.append({
                    "name": file_path.name,
                    "url": f"/images/{file_path.name}",
                    "size": file_path.stat().st_size
                })
        
        return JSONResponse(content={
            "images": image_files,
            "count": len(image_files)
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/images/{filename}")
async def delete_image(filename: str):
    """Delete an image from the images folder."""
    try:
        file_path = images_folder / filename
        
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Image not found")
        
        file_path.unlink()
        
        return JSONResponse(content={
            "status": "success",
            "message": f"Image {filename} deleted successfully"
        })
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "AI Image Semantic Search"}


@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup."""
    print("="*60)
    print("AI Image Semantic Search API")
    print("="*60)
    print(f"Images folder: {images_folder}")
    print(f"Vector DB type: {settings.vector_db_type}")
    print(f"Server: http://{settings.host}:{settings.port}")
    print("="*60)
    
    # Try to load existing index
    search_engine.vector_store.load_index()


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app:app",
        host=settings.host,
        port=settings.port,
        reload=True
    )
