#!/bin/bash

echo "🎬 Movie Search Setup"
echo "===================="

cd backend

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating Python virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

echo "📦 Installing Python dependencies..."
pip install -r requirements.txt

echo ""
echo "📊 Ingesting movie data and generating embeddings..."
echo "This will take about 1-2 minutes on first run..."
python ingest.py

echo ""
echo "🚀 Starting API server..."
echo "Backend running at: http://localhost:8000"
echo "Frontend: Open frontend/index.html in your browser"
echo ""
echo "Press Ctrl+C to stop the server"
uvicorn main:app --reload