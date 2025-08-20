import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import os

def ingest_movies():
    print("Starting movie data ingestion...")
    
    csv_path = "../data/IMDB-Movie-Data.csv"
    df = pd.read_csv(csv_path)
    
    print(f"Loaded {len(df)} movies from CSV")
    
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    
    print("Initializing ChromaDB...")
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    
    try:
        chroma_client.delete_collection(name="movies")
        print("Deleted existing collection")
    except:
        print("No existing collection to delete")
    
    collection = chroma_client.create_collection(
        name="movies",
        embedding_function=sentence_transformer_ef
    )
    
    print("Processing movies and generating embeddings...")
    
    documents = []
    metadatas = []
    ids = []
    
    for idx, row in df.iterrows():
        text_for_embedding = f"""
        Title: {row['Title']}
        Genre: {row['Genre']}
        Description: {row['Description']}
        Director: {row['Director']}
        Actors: {row['Actors']}
        Year: {row['Year']}
        """
        
        documents.append(text_for_embedding)
        
        revenue_value = row['Revenue (Millions)'] if pd.notna(row['Revenue (Millions)']) else 0
        
        metadatas.append({
            'title': str(row['Title']),
            'genre': str(row['Genre']),
            'description': str(row['Description']),
            'director': str(row['Director']),
            'actors': str(row['Actors']),
            'year': str(row['Year']),
            'runtime': str(row['Runtime (Minutes)']),
            'rating': str(row['Rating']),
            'votes': str(row['Votes']),
            'revenue': str(revenue_value),
            'metascore': str(row['Metascore']) if pd.notna(row['Metascore']) else '0'
        })
        
        ids.append(f"movie_{idx}")
        
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1} movies...")
    
    print("Adding all movies to ChromaDB (this may take a minute)...")
    
    batch_size = 100
    for i in range(0, len(documents), batch_size):
        end_idx = min(i + batch_size, len(documents))
        collection.add(
            documents=documents[i:end_idx],
            metadatas=metadatas[i:end_idx],
            ids=ids[i:end_idx]
        )
        print(f"Added batch {i//batch_size + 1}/{(len(documents) + batch_size - 1)//batch_size}")
    
    print(f"\n✅ Successfully ingested {len(documents)} movies!")
    print(f"Collection count: {collection.count()}")
    
    print("\nTesting with a sample query...")
    results = collection.query(
        query_texts=["space adventure sci-fi"],
        n_results=3
    )
    
    print("\nTop 3 results for 'space adventure sci-fi':")
    for i, title in enumerate(results['metadatas'][0]):
        print(f"  {i+1}. {title['title']} ({title['year']}) - {title['genre']}")
    
    print("\n✅ Ingestion complete! The API is ready to use.")

if __name__ == "__main__":
    ingest_movies()