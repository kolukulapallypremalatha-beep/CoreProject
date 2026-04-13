"""
CSC 790: Information Retrieval
Final Project - Movie Script Similarity Search
Team: Kaushik Budida, Premalatha Kolukulapally
"""
"""
               How to run the code:
1. Open terminal(make sure all the required libraries are installed before running the program) and set the path where the folder is located
2. Next, for mac: type python3 moviesimilarity.py
         for windows: type python moviesimilarity.py
3. When the program it displays "Enter a movie plot, summary, or few script lines:"
      For example give the prompt as "a soldier fighting in a war"
4. After giving the movie plot it will ask the user to "enter top-k value:" then the user should give number to view the output
5. After entering the k value it will displays the top-k values as "Top Similar Movies:"
"""

import pandas as pd
import re
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_score, recall_score, f1_score
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from rank_bm25 import BM25Okapi

# Movie Similarity class(TF-IDF,Word2Vec, BM25)

class MovieSimilarityMatcher:

    def __init__(self, movie_csv):
        """
        Loads movie dataset and builds all similarity models.
        Required CSV columns: title, plot, genre
        """
        self.movie_df = pd.read_csv(movie_csv) # Loads movie dataset from csv file

        self.movie_df.columns = [c.lower().strip() for c in self.movie_df.columns] # Convert column names to lowercase and remove spaces
        
        if not all(col in self.movie_df.columns for col in ["title", "plot", "genre"]): #Ensure required columns exist in the dataset
            raise ValueError("CSV must contain: title, plot, genre")

        self.movie_df["clean_plot"] = self.movie_df["plot"].apply(self.normalization) # Clean movie plots using normalization

        self.vectorizer = TfidfVectorizer() # Build TF-IDF Vectorizer and generate TF-IDF matrix for all movie plots
        self.tfidf_matrix = self.vectorizer.fit_transform(self.movie_df["clean_plot"])

        words = [word_tokenize(text) for text in self.movie_df["clean_plot"]] # Train Word2Vec model using tokenized movie plots
        self.w2v_model = Word2Vec(words, vector_size=100, window=5, min_count=1, workers=4)

        bm25_corpus = [plot.split() for plot in self.movie_df["clean_plot"]] # Train BM25 model on the cleaned movie plots
        self.bm25_model = BM25Okapi(bm25_corpus)

    # Text Normalization

    def normalization(self, text):
        """
        Cleans and normalizes text:
        - Converts to lowercase
        - Removes special characters
        - Tokenizes words
        """
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        tokens = word_tokenize(text)
        return " ".join(tokens)

    # Word2Vec vectorization
    """
        Converts text into a Word2Vec numerical vector
        by averaging all word vectors in the sentence.
    """
    def vectorize(self, text):
        tokens = word_tokenize(text)
        vectors = [self.w2v_model.wv[word] for word in tokens if word in self.w2v_model.wv]
        return np.mean(vectors, axis=0) if vectors else np.zeros(100)

    # TF-IDF similarity

    def tfidf_sim(self, query):  # Computes cosine similarity using TF-IDF model.
        query_vec = self.vectorizer.transform([self.normalization(query)])
        return cosine_similarity(query_vec, self.tfidf_matrix)[0]

    # Word2Vec similarity

    def word2vec_sim(self, query):  # Computes cosine similarity using Word2Vec.
        query_vec = self.vectorize(self.normalization(query))
        movie_vecs = np.array([self.vectorize(t) for t in self.movie_df["clean_plot"]])
        return cosine_similarity([query_vec], movie_vecs)[0]

    # BM25 similarity
    def bm25_sim(self, query):  #Computes BM25 ranking scores.
        tokenized_query = self.normalization(query).split()
        return np.array(self.bm25_model.get_scores(tokenized_query))

    # Combined similarity (tf-idf, w2v, bm25)

    def similarity(self, query): 
        """
        Combines TF-IDF, Word2Vec, and BM25 scores
        by averaging them to get final similarity score.
        """
        tfidf_scores = self.tfidf_sim(query)
        w2v_scores = self.word2vec_sim(query)
        bm25_scores = self.bm25_sim(query)

        return (tfidf_scores + w2v_scores + bm25_scores) / 3

    
    # Print top-k movies

    def print_top_movies(self, query, top_k=5): # Displays the Top-K most similar movies
        sim_scores = self.similarity(query)
        top_indices = sim_scores.argsort()[-top_k:][::-1]

        print("\nTop Similar Movies:\n")

        for rank, idx in enumerate(top_indices, start=1):
            print(f"Rank {rank}:")
            print(f"  Movie: {self.movie_df.loc[idx, 'title']}")
            print(f"  Genre: {self.movie_df.loc[idx, 'genre']}")
            print(f"  Score: {sim_scores[idx]:.5f}")
            print()

    # Evaluation
    """
    Evaluates the model using:
        - Precision
        - Recall
        - F1-Score
    """

    def evaluate_model(self, k):

        ground_truth = []
        predicted = []

        for i in range(len(self.movie_df)):  ## Loop through every movie as a query

            query = self.movie_df.loc[i, "plot"]
            query_genre = str(self.movie_df.loc[i, "genre"]).lower()

            sim_scores = self.similarity(query)  # Get similarity scores and top matches
            top_indices = sim_scores.argsort()[-(k + 1):][::-1]

            retrieved = [idx for idx in top_indices if idx != i][:k] # Remove the same movie from results

            for r in retrieved: # Check if retrieved movies match the genre
                movie_genre = str(self.movie_df.loc[r, "genre"]).lower()
                actual = 1 if any(g in movie_genre for g in query_genre.split(",")) else 0
                predicted_value = 1 if sim_scores[r] > 0 else 0

                ground_truth.append(actual)
                predicted.append(predicted_value)

        precision = precision_score(ground_truth, predicted) # Compute evaluation metrics
        recall = recall_score(ground_truth, predicted)
        f1 = f1_score(ground_truth, predicted)

        print("\nEvaluation Results:")
        print(f"Precision: {precision:.3f}")
        print(f"Recall:    {recall:.3f}")
        print(f"F1-Score:  {f1:.3f}")

# main function

def main():

    movie_df_path = "merged_movies_sample.csv" # Dataset file name
    movie_matcher = MovieSimilarityMatcher(movie_df_path) # Create movie similarity object

    query = input("\nEnter a movie plot, summary, or few script lines:\n> ").strip() # User input query

    k = input("Enter Top-K value: ").strip() # Get Top-K movie results from user
    k = int(k) if k.isdigit() else 5

    movie_matcher.print_top_movies(query, top_k=k) # Display movie recommendations

    movie_matcher.evaluate_model(k) # Evaluate the system

if __name__ == "__main__":
    main()
