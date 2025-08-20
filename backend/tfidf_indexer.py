import pandas as pd
import chromadb
from collections import Counter
import math
import pickle
import re

def build_tfidf_index():
    """Build TF-IDF index for all words in the movie corpus"""
    
    print("Building TF-IDF index...")
    
    # Load the CSV
    csv_path = "../data/IMDB-Movie-Data.csv"
    df = pd.read_csv(csv_path)
    
    # Document frequency counter
    document_frequencies = Counter()
    total_docs = len(df)
    
    # Token frequency per document
    all_documents = []
    
    for idx, row in df.iterrows():
        # Combine relevant text fields
        text = f"{row['Title']} {row['Genre']} {row['Director']} {row['Actors']} {row['Description']}"
        
        # Tokenize (simple word splitting, lowercase, remove punctuation)
        tokens = re.findall(r'\b[a-z]+\b', text.lower())
        
        # Get unique tokens for this document
        unique_tokens = set(tokens)
        
        # Update document frequency
        for token in unique_tokens:
            document_frequencies[token] += 1
        
        all_documents.append({
            'id': idx,
            'tokens': tokens,
            'unique_tokens': unique_tokens,
            'title': row['Title'],
            'actors': row['Actors'],
            'director': row['Director']
        })
    
    # Calculate IDF scores
    idf_scores = {}
    for token, df_count in document_frequencies.items():
        # IDF = log(total_docs / doc_frequency)
        idf_scores[token] = math.log(total_docs / df_count)
    
    # Build inverted index with TF-IDF scores
    inverted_index = {}
    
    for doc in all_documents:
        # Calculate term frequency for this document
        tf_counter = Counter(doc['tokens'])
        doc_length = len(doc['tokens'])
        
        for token, count in tf_counter.items():
            # TF = count / doc_length (normalized)
            tf = count / doc_length if doc_length > 0 else 0
            
            # TF-IDF = TF * IDF
            tfidf = tf * idf_scores[token]
            
            if token not in inverted_index:
                inverted_index[token] = []
            
            inverted_index[token].append({
                'doc_id': doc['id'],
                'tfidf': tfidf,
                'title': doc['title'],
                'actors': doc['actors'],
                'director': doc['director']
            })
    
    # Save the index
    index_data = {
        'idf_scores': idf_scores,
        'inverted_index': inverted_index,
        'document_frequencies': dict(document_frequencies),
        'total_docs': total_docs
    }
    
    with open('tfidf_index.pkl', 'wb') as f:
        pickle.dump(index_data, f)
    
    print(f"✅ TF-IDF index built with {len(idf_scores)} unique tokens")
    
    # Show some statistics
    sorted_by_idf = sorted(idf_scores.items(), key=lambda x: x[1], reverse=True)
    
    print("\n📊 Most unique/important words (high IDF):")
    for word, idf in sorted_by_idf[:10]:
        print(f"  {word}: {idf:.2f} (appears in {document_frequencies[word]} docs)")
    
    print("\n📊 Most common words (low IDF):")
    for word, idf in sorted_by_idf[-10:]:
        print(f"  {word}: {idf:.2f} (appears in {document_frequencies[word]} docs)")
    
    # Test: Show IDF for specific terms
    test_terms = ['jonah', 'hill', 'the', 'movie', 'action']
    print("\n📊 IDF scores for test terms:")
    for term in test_terms:
        if term in idf_scores:
            print(f"  '{term}': {idf_scores[term]:.2f} (appears in {document_frequencies[term]} docs)")
        else:
            print(f"  '{term}': Not found in corpus")
    
    return index_data

if __name__ == "__main__":
    build_tfidf_index()