
# Install required libraries
!pip install sentence-transformers scikit-learn numpy

import sqlite3
import numpy as np
import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Initialize the embedding model (HuggingFace)
print("Loading AI Model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Set up SQLite Database (In-memory for speed)
conn = sqlite3.connect(':memory:')
cursor = conn.cursor()
cursor.execute('''CREATE TABLE candidates (id INTEGER PRIMARY KEY, name TEXT, profile TEXT, embedding TEXT)''')

# 3. Insert Generic Mock Candidate Data
candidates = [
    ("Alice", "Experienced in React, Node.js, and frontend development. Built responsive UI."),
    ("Bob", "Backend engineer with Python, SQL, and FastAPI. Experience with vector databases and RAG."),
    ("Charlie", "Data scientist focused on machine learning, pandas, and predictive modeling.")
]

print("Vectorizing candidates and storing in SQLite...")
for name, profile in candidates:
    embedding = model.encode(profile).tolist() # Convert to list for JSON storage
    cursor.execute("INSERT INTO candidates (name, profile, embedding) VALUES (?, ?, ?)", (name, profile, json.dumps(embedding)))
conn.commit()

# 4. The Job Description Query
job_description = "Looking for a backend developer skilled in Python and databases to build AI systems."
jd_embedding = model.encode(job_description).reshape(1, -1)

# 5. Retrieve and Match (RAG Pipeline)
cursor.execute("SELECT name, profile, embedding FROM candidates")
results = cursor.fetchall()

best_match = None
highest_score = -1

print("\n--- SkillSync Semantic Match Results ---")
for row in results:
    name, profile, emb_str = row
    cand_embedding = np.array(json.loads(emb_str)).reshape(1, -1)

    # Calculate Semantic Similarity
    score = cosine_similarity(jd_embedding, cand_embedding)[0][0] * 100
    print(f"Candidate: {name} | Match Score: {score:.1f}%")

    if score > highest_score:
        highest_score = score
        best_match = name

print(f"\n✅ Best Match: {best_match} ({highest_score:.1f}%)")

