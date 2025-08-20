# 🎬 Semantic Movie Search

A semantic search application for exploring the IMDB movie dataset using natural language queries.

## Features

- **Semantic Search**: Understands meaning, not just keywords
- **Natural Language**: Search with queries like "space adventures" or "romantic comedies with happy endings"
- **Fast Results**: Vector embeddings provide instant semantic matching
- **Clean UI**: Simple, responsive interface with real-time search

## Quick Start

### Option 1: Automated Setup (Recommended)
```bash
cd movie-search
./start.sh
```
This will create a virtual environment, install dependencies, process the data, and start the server.

### Option 2: Manual Setup

1. **Navigate to backend:**
```bash
cd movie-search/backend
```

2. **Create and activate virtual environment:**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Process movie data (first time only):**
```bash
python ingest.py
```
This generates embeddings for all movies (~1-2 minutes).

5. **Start the backend:**
```bash
uvicorn main:app --reload
```

6. **Open the frontend:**
Open `movie-search/frontend/index.html` in your browser

## Tech Stack

- **Backend**: FastAPI (Python)
- **Vector Database**: ChromaDB
- **Embeddings**: Sentence-Transformers (all-MiniLM-L6-v2)
- **Frontend**: Vanilla JavaScript with Tailwind CSS

## How It Works

1. Movie descriptions, genres, and metadata are converted to vector embeddings
2. User queries are embedded using the same model
3. ChromaDB finds the most similar movies using cosine similarity
4. Results are ranked by semantic relevance, not keyword matching

## Example Queries

- "movies about artificial intelligence"
- "dark psychological thrillers"
- "feel-good animated films"
- "epic historical battles"
- "space adventures with aliens"
- "romantic comedies set in New York"

## API Endpoints

- `POST /search` - Search for movies
- `GET /health` - Check server status
- `GET /stats` - Get collection statistics

## Project Structure

```
movie-search/
├── backend/
│   ├── main.py          # FastAPI server
│   ├── ingest.py        # Data processing
│   └── chroma_db/       # Vector database
├── frontend/
│   └── index.html       # Web interface
└── data/
    └── IMDB-Movie-Data.csv
```