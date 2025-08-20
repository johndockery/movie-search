from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
from typing import List, Optional, Dict
import os
import re
from difflib import SequenceMatcher

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

chroma_client = chromadb.PersistentClient(path="./chroma_db")

try:
    collection = chroma_client.get_collection(
        name="movies",
        embedding_function=sentence_transformer_ef
    )
    print("Loaded existing movie collection")
except:
    collection = None
    print("Movie collection not found. Please run ingest.py first")

class SearchRequest(BaseModel):
    query: str
    limit: Optional[int] = 10
    hybrid_mode: Optional[bool] = True

class MovieResult(BaseModel):
    title: str
    description: str
    genre: str
    director: str
    actors: str
    year: int
    rating: float
    runtime: int
    revenue: Optional[float]
    score: float
    match_type: str

def calculate_keyword_score(query: str, text: str) -> float:
    """Calculate keyword matching score using fuzzy matching"""
    if not text:
        return 0.0
    
    query_lower = query.lower()
    text_lower = text.lower()
    
    # Exact match
    if query_lower in text_lower:
        return 1.0
    
    # Word-by-word matching
    query_words = query_lower.split()
    text_words = text_lower.split()
    
    # Check if all query words are in text
    all_words_found = all(any(qw in tw for tw in text_words) for qw in query_words)
    if all_words_found:
        return 0.9
    
    # Fuzzy matching for partial matches
    max_ratio = 0
    for query_word in query_words:
        for text_word in text_words:
            ratio = SequenceMatcher(None, query_word, text_word).ratio()
            max_ratio = max(max_ratio, ratio)
    
    return max_ratio * 0.8

def is_likely_person_name(query: str) -> bool:
    """Check if query is likely a person's name"""
    words = query.split()
    if len(words) in [2, 3]:
        # Check if words are capitalized (like names)
        return all(word[0].isupper() for word in words if word)
    return False

def hybrid_search(query: str, limit: int = 10) -> List[Dict]:
    """Perform hybrid search combining semantic and keyword matching"""
    
    # Step 1: Semantic search
    semantic_results = collection.query(
        query_texts=[query],
        n_results=limit * 2  # Get more results for merging
    )
    
    # Step 2: Keyword search in metadata
    keyword_results = None
    if is_likely_person_name(query):
        # Search specifically in actors and directors fields
        where_clause = {
            "$or": [
                {"actors": {"$contains": query}},
                {"director": {"$contains": query}}
            ]
        }
        try:
            keyword_results = collection.get(
                where=where_clause,
                limit=limit
            )
        except:
            # Fallback to simpler search if OR operator not supported
            keyword_results = collection.get(limit=limit)
    
    # Step 3: Combine and score results
    movie_scores = {}
    
    # Process semantic results
    for i in range(len(semantic_results['ids'][0])):
        movie_id = semantic_results['ids'][0][i]
        metadata = semantic_results['metadatas'][0][i]
        distance = semantic_results['distances'][0][i]
        
        # Semantic score (0-1, higher is better)
        semantic_score = max(0, 1 - (distance / 2))
        
        # Keyword score for actors/directors
        actor_score = calculate_keyword_score(query, metadata.get('actors', ''))
        director_score = calculate_keyword_score(query, metadata.get('director', ''))
        title_score = calculate_keyword_score(query, metadata.get('title', ''))
        
        # Combined keyword score
        keyword_score = max(actor_score, director_score, title_score * 0.8)
        
        # Weighted final score
        # If it's a person name query, weight keyword matching higher
        if is_likely_person_name(query):
            final_score = (keyword_score * 0.7) + (semantic_score * 0.3)
            match_type = "keyword" if keyword_score > 0.5 else "semantic"
        else:
            final_score = (semantic_score * 0.7) + (keyword_score * 0.3)
            match_type = "semantic" if semantic_score > keyword_score else "keyword"
        
        movie_scores[movie_id] = {
            'metadata': metadata,
            'score': final_score,
            'match_type': match_type,
            'semantic_score': semantic_score,
            'keyword_score': keyword_score
        }
    
    # Process keyword-only results if available
    if keyword_results and keyword_results['ids']:
        for i, movie_id in enumerate(keyword_results['ids']):
            if movie_id not in movie_scores:
                metadata = keyword_results['metadatas'][i] if keyword_results['metadatas'] else {}
                
                # Get semantic score for this result
                try:
                    single_result = collection.query(
                        query_texts=[query],
                        where={"title": metadata.get('title', '')},
                        n_results=1
                    )
                    if single_result['ids'][0]:
                        distance = single_result['distances'][0][0]
                        semantic_score = max(0, 1 - (distance / 2))
                    else:
                        semantic_score = 0
                except:
                    semantic_score = 0
                
                actor_score = calculate_keyword_score(query, metadata.get('actors', ''))
                director_score = calculate_keyword_score(query, metadata.get('director', ''))
                keyword_score = max(actor_score, director_score)
                
                final_score = (keyword_score * 0.8) + (semantic_score * 0.2)
                
                movie_scores[movie_id] = {
                    'metadata': metadata,
                    'score': final_score,
                    'match_type': 'keyword',
                    'semantic_score': semantic_score,
                    'keyword_score': keyword_score
                }
    
    # Sort by score and return top results
    sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1]['score'], reverse=True)
    
    results = []
    for movie_id, data in sorted_movies[:limit]:
        metadata = data['metadata']
        results.append({
            'title': metadata['title'],
            'description': metadata['description'],
            'genre': metadata['genre'],
            'director': metadata['director'],
            'actors': metadata['actors'],
            'year': int(metadata['year']),
            'rating': float(metadata['rating']),
            'runtime': int(metadata['runtime']),
            'revenue': float(metadata['revenue']) if metadata['revenue'] else None,
            'score': round(data['score'], 3),
            'match_type': data['match_type']
        })
    
    return results

@app.get("/health")
async def health_check():
    return {"status": "healthy", "collection_loaded": collection is not None}

@app.post("/search", response_model=List[MovieResult])
async def search_movies(request: SearchRequest):
    if not collection:
        raise HTTPException(status_code=503, detail="Movie collection not initialized. Please run ingest.py")
    
    try:
        if request.hybrid_mode:
            # Use hybrid search
            results = hybrid_search(request.query, request.limit)
            movies = [MovieResult(**result) for result in results]
            return movies
        else:
            # Use original semantic-only search
            results = collection.query(
                query_texts=[request.query],
                n_results=request.limit
            )
            
            movies = []
            for i in range(len(results['ids'][0])):
                metadata = results['metadatas'][0][i]
                distance = results['distances'][0][i]
                
                score = max(0, 1 - (distance / 2))
                
                movies.append(MovieResult(
                    title=metadata['title'],
                    description=metadata['description'],
                    genre=metadata['genre'],
                    director=metadata['director'],
                    actors=metadata['actors'],
                    year=int(metadata['year']),
                    rating=float(metadata['rating']),
                    runtime=int(metadata['runtime']),
                    revenue=float(metadata['revenue']) if metadata['revenue'] else None,
                    score=round(score, 3),
                    match_type="semantic"
                ))
            
            return movies
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")

@app.get("/stats")
async def get_stats():
    if not collection:
        return {"status": "Collection not initialized"}
    
    return {
        "total_movies": collection.count(),
        "embedding_model": "all-MiniLM-L6-v2",
        "status": "ready",
        "features": ["semantic_search", "hybrid_search", "keyword_matching"]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)