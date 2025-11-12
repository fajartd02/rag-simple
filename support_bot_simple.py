from dotenv import load_dotenv
import chromadb
import os
from sentence_transformers import SentenceTransformer
from openai import OpenAI

load_dotenv()
API_KEY = os.getenv("LLM_API_KEY")

# ==========================================
# STEP 1: LOAD OUR STORE DOCUMENTATION
# ==========================================
# Read the store policies from the file
with open("store_policies.txt", "r", encoding="utf-8") as f:
    full_document = f.read()

# Print so you can see what we loaded
print("📄 Loaded store documentation:")
print(full_document[:200] + "...\n")

# ==========================================
# STEP 2: BREAK INTO CHUNKS
# ==========================================
# Why? Because we want to find specific, relevant pieces of information
# We'll split by double newlines (paragraph breaks)
chunks = full_document.split("\n\n")

# Remove empty chunks and clean up
chunks = [chunk.strip() for chunk in chunks if chunk.strip()]

print(f"✂️  Split document into {len(chunks)} chunks")
print(f"Example chunk: '{chunks[0][:100]}...'\n")

# ==========================================
# STEP 3: CONVERT CHUNKS TO EMBEDDINGS
# ==========================================
# This is where we convert text to numbers!
# We use a free model that runs on your computer
print("🔢 Converting text to embeddings (numbers)...")

# Load the embedding model
# "all-MiniLM-L6-v2" is a good, fast, free model
embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# Convert each chunk to embeddings
chunk_embeddings = embedding_model.encode(chunks)

print(f"✅ Created embeddings with {len(chunk_embeddings[0])} dimensions")
print(f"Example: '{chunks[0][:50]}...' → [{chunk_embeddings[0][:3]}...]")
print()

# ==========================================
# STEP 4: STORE IN VECTOR DATABASE
# ==========================================
# This is our smart filing cabinet!
print("💾 Storing embeddings in vector database...")

# Create a ChromaDB client that persists to disk
# This will create a folder called "chroma_db" in your project directory
client = chromadb.PersistentClient(path="./chroma_db")

# Try to get existing collection, or create new one
try:
    collection = client.get_collection(name="store_docs")
    print("✅ Loaded existing database from disk\n")
except:
    collection = client.create_collection(name="store_docs")
    
    # Store each chunk with its embedding (only if creating new)
    for i, (chunk, embedding) in enumerate(zip(chunks, chunk_embeddings)):
        collection.add(
            ids=[f"chunk_{i}"],           # Unique ID for each chunk
            embeddings=[embedding.tolist()],  # The numbers
            documents=[chunk],             # The actual text
        )
    print(f"✅ Stored {len(chunks)} chunks in database\n")

# ==========================================
# STEP 5: SETUP OPENAI FOR ANSWERING
# ==========================================
# You need an OpenAI API key for this part
# Get one at: https://platform.openai.com/api-keys
openai_client = OpenAI(api_key=API_KEY)

# ==========================================
# STEP 6: THE QUERY FUNCTION - THIS IS RAG!
# ==========================================
def ask_question(question):
    """
    This function takes a question and returns an answer using RAG
    """
    print(f"\n{'='*60}")
    print(f"❓ Question: {question}")
    print(f"{'='*60}\n")

    # STEP 6.1: Convert question to embeddings
    print("1️⃣ Converting question to embeddings...")
    question_embedding = embedding_model.encode([question])[0]
    print(f"   → Question converted to {len(question_embedding)} numbers\n")

    # STEP 6.2: Find similar chunks (THE RETRIEVAL PART!)
    print("2️⃣ Searching for relevant information...")
    results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=3  # Get top 3 most similar chunks
    )

    retrieved_chunks = results['documents'][0]

    print(f"   → Found {len(retrieved_chunks)} relevant chunks:")
    for i, chunk in enumerate(retrieved_chunks):
        print(f"   {i+1}. {chunk[:80]}...")
    print()

    # STEP 6.3: Create context from retrieved chunks
    context = "\n\n".join(retrieved_chunks)

    # STEP 6.4: Build the prompt for ChatGPT (THE AUGMENTED PART!)
    print("3️⃣ Creating prompt with retrieved information...\n")

    prompt = f"""You are a helpful customer support assistant for JarMart, an electronics store.

Here is relevant information from our store documentation:
---
{context}
---

Customer Question: {question}

Instructions:
- Answer based STRICTLY and ONLY on the information provided above
- Do NOT use any external knowledge or make assumptions
- If the specific information is not in the context above, you MUST say "I don't have that information in our documentation"
- Do NOT suggest that we might have products unless they are explicitly mentioned in the context
- Be helpful and friendly, but stay within the bounds of the provided information

Answer:"""

    # STEP 6.5: Get answer from ChatGPT (THE GENERATION PART!)
    print("4️⃣ Asking ChatGPT to generate an answer...\n")

    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0  # 0 = more focused, less creative
    )

    answer = response.choices[0].message.content

    # Display the answer
    print(f"{'='*60}")
    print(f"💬 ANSWER:")
    print(f"{'='*60}")
    print(answer)
    print(f"{'='*60}\n")

    return answer

# ==========================================
# STEP 7: TEST IT!
# ==========================================
if __name__ == "__main__":
    print("\n🤖 JarMart Customer Support Bot Ready!\n")

    # Test with different questions
    test_questions = [
        "How many days do I have to return a product?",
        "What comes with the Sony headphones?",
        "How much does express shipping cost?",
        "Do you sell laptops?"  # This should say "I don't have that info"
    ]

    for question in test_questions:
        ask_question(question)
        input("Press Enter to continue to next question...")