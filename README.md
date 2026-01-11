# 🔍 AI Image Semantic Search

A powerful image semantic search system that allows you to search through images using natural language queries. Built with LangChain, OpenAI's vision models, and vector databases.

## ✨ Features

- **🖼️ Image Ingestion**: Automatically load and process images from a folder
- **🤖 AI-Powered Descriptions**: Generate detailed, structured descriptions using OpenAI's vision model (GPT-4 Vision)
- **🔢 Vector Embeddings**: Convert descriptions to embeddings using OpenAI's embedding API
- **💾 Vector Storage**: Store embeddings in FAISS or Chroma vector databases
- **🔍 Semantic Search**: Natural language search with similarity scoring
- **🌐 Web Interface**: Beautiful Tailwind CSS frontend with real-time search
- **⚡ FastAPI Backend**: High-performance REST API

## 🏗️ Architecture

```
┌─────────────────┐
│   User Query    │
└────────┬────────┘
         │
         v
┌─────────────────────────────────────┐
│         FastAPI Backend             │
│  ┌────────────────────────────┐     │
│  │    Search Engine           │     │
│  │  ┌──────────────────────┐  │     │
│  │  │  Image Processor     │  │     │
│  │  │  (GPT-4 Vision)      │  │     │
│  │  └──────────────────────┘  │     │
│  │  ┌──────────────────────┐  │     │
│  │  │  Vector Store        │  │     │
│  │  │  (FAISS/Chroma)      │  │     │
│  │  └──────────────────────┘  │     │
│  └────────────────────────────┘     │
└─────────────────────────────────────┘
         │
         v
┌─────────────────┐
│  Search Results │
│  (Images +      │
│   Descriptions) │
└─────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- OpenAI API Key
- pip

### Installation

1. **Clone or navigate to the project directory**

```bash
cd AI_Image_finder
```

2. **Create a virtual environment**

```bash
python -m venv venv
source venv/bin/activate  # On Windows:  venv\Scripts\activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

4. **Configure environment variables**

Edit the `.env` file and add your OpenAI API key:

```env
OPENAI_API_KEY=your_actual_openai_api_key_here
VECTOR_DB_TYPE=faiss
VECTOR_DB_PATH=./vector_db
IMAGE_FOLDER_PATH=./images
SUPPORTED_FORMATS=.jpg,.jpeg,.png
HOST=0.0.0.0
PORT=8000
```

5. **Add images to the `images` folder**

```bash
# Copy your images to the images folder
cp /path/to/your/images/*.jpg ./images/
```

## 💻 Usage

### Option 1: Web Interface (Recommended)

1. **Start the FastAPI server**

```bash
python app.py
```

2. **Open your browser**

Navigate to: `http://localhost:8000`

3. **Index your images**

Click the "Index Images" button in the top-right corner

4. **Search**

Enter a natural language query like:
- "person riding a bicycle"
- "sunset over mountains"
- "dog playing in the park"

### Option 2: Command Line Interface

**Interactive search:**

```bash
python search_engine.py
```

**Programmatic usage:**

```python
from search_engine import ImageSemanticSearch

# Initialize search engine
search_engine = ImageSemanticSearch()

# Index images
result = search_engine.index_images()
print(f"Indexed {result['image_count']} images")

# Search
results = search_engine.search("person riding bicycle", top_k=5)

for i, result in enumerate(results, 1):
    print(f"\nResult {i}:")
    print(f"  Image: {result['image_name']}")
    print(f"  Score: {result['similarity_score']:.4f}")
    print(f"  Description: {result['description'][:150]}...")
```

### Option 3: Individual Modules

**Process images only:**

```bash
python image_processor.py
```

**Test vector store:**

```bash
python vector_store.py
```

## 📁 Project Structure

```
AI_Image_finder/
├── app.py                      # FastAPI web server
├── search_engine.py            # Main search orchestration
├── image_processor.py          # Image ingestion & description
├── vector_store.py             # Vector database management
├── config.py                   # Configuration management
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables
├── .env.example               # Environment template
├── .gitignore                 # Git ignore rules
├── README.md                  # This file
├── frontend/
│   └── index.html             # Web interface
├── images/                    # Place your images here
└── vector_db/                 # Vector database storage (auto-created)
```

## 🎯 API Endpoints

### `GET /api/status`
Get system status and indexing information

### `POST /api/index`
Index all images in the configured folder

**Request:**
```json
{
  "force_rebuild": false
}
```

### `POST /api/search`
Search for images using natural language

**Request:**
```json
{
  "query": "person riding a bicycle",
  "top_k": 5
}
```

**Response:**
```json
{
  "query": "person riding a bicycle",
  "results": [
    {
      "image_name": "bike.jpg",
      "image_url": "/images/bike.jpg",
      "description": "A man riding a red bicycle...",
      "similarity_score": 0.8542
    }
  ],
  "count": 5
}
```

### `GET /api/images`
List all images in the images folder

### `POST /api/upload`
Upload a new image

### `DELETE /api/images/{filename}`
Delete an image

## 🔧 Configuration

### Vector Database Options

**FAISS (Default - Fast, In-Memory)**
```env
VECTOR_DB_TYPE=faiss
```

**Chroma (Persistent, Feature-Rich)**
```env
VECTOR_DB_TYPE=chroma
```

### OpenAI Models

The system uses:
- **Vision Model**: `gpt-4-vision-preview` (for image understanding)
- **Embedding Model**: `text-embedding-3-small` (for vector embeddings)

You can customize these in [config.py](config.py).

## 📊 How It Works

1. **Image Ingestion**: System loads images from the configured folder
2. **Description Generation**: Each image is analyzed by GPT-4 Vision to generate a detailed textual description
3. **Embedding Creation**: Descriptions are converted to vector embeddings using OpenAI's embedding model
4. **Vector Storage**: Embeddings are stored in a vector database (FAISS/Chroma) with metadata
5. **Semantic Search**: User queries are embedded and compared against stored vectors using similarity search
6. **Results Ranking**: Top matching images are returned with similarity scores

## 🎨 Frontend Features

- **Responsive Design**: Works on desktop, tablet, and mobile
- **Real-time Search**: Instant results as you search
- **Image Preview**: Visual results with similarity scores
- **Status Dashboard**: Monitor system health and indexed images
- **Beautiful UI**: Modern design with Tailwind CSS

## 🐛 Troubleshooting

### Images not loading
- Ensure images are in the `images` folder
- Check file formats (JPG, JPEG, PNG supported)
- Verify folder permissions

### Index build fails
- Check OpenAI API key is valid
- Ensure you have API credits
- Check network connectivity

### Search returns no results
- Ensure images are indexed first
- Try broader search queries
- Check vector database is properly initialized

### API Key Error
```
Error: OpenAI API key not found
```
Solution: Add your OpenAI API key to the `.env` file

## 📝 Example Queries

- "person riding a bicycle"
- "sunset over the ocean"
- "dog playing with a ball"
- "city skyline at night"
- "children laughing and playing"
- "red sports car"
- "mountain landscape with snow"
- "coffee cup on a wooden table"


## 📚 Technologies Used

- **LangChain**: Framework for LLM applications
- **OpenAI GPT-4 Vision**: Image understanding
- **OpenAI Embeddings**: Text vectorization
- **FAISS**: Facebook AI Similarity Search
- **Chroma**: Vector database
- **FastAPI**: Modern web framework
- **Tailwind CSS**: Utility-first CSS framework
- **Python 3.8+**: Programming language


## 📄 License

This project is for educational purposes. Please ensure compliance with OpenAI's usage policies.

## 🙏 Acknowledgments

- OpenAI for GPT-4 Vision and Embeddings API
- LangChain for the excellent framework
- FastAPI for the web framework
- FAISS and Chroma for vector storage

