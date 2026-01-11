"""
RAG Pipeline Main Script
Question-Answering system using Pinecone and OpenAI
"""

import os
import openai
from pinecone import Pinecone
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
INDEX_NAME = "rag-documents"

def initialize_rag_system():
    """Initialize Pinecone and OpenAI clients"""
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)
    openai_client = openai.OpenAI(api_key=OPENAI_API_KEY)
    
    return index, openai_client

def get_query_embedding(query, openai_client):
    """Get embedding for the query"""
    response = openai_client.embeddings.create(
        input=query,
        model="text-embedding-ada-002"
    )
    return response.data[0].embedding

def retrieve_relevant_chunks(query, index, openai_client, k=5):
    """Retrieve top-k relevant chunks from Pinecone"""
    # Get query embedding
    query_embedding = get_query_embedding(query, openai_client)
    
    # Search Pinecone
    results = index.query(
        vector=query_embedding,
        top_k=k,
        include_metadata=True
    )
    
    # Extract relevant texts
    relevant_chunks = []
    for match in results['matches']:
        relevant_chunks.append({
            'text': match['metadata']['text'],
            'score': match['score'],
            'source': match['metadata']['source']
        })
    
    return relevant_chunks

def generate_answer(query, relevant_chunks, openai_client):
    """Generate answer using OpenAI with retrieved context"""
    # Prepare context from relevant chunks
    context = "\n\n".join([chunk['text'] for chunk in relevant_chunks])
    
    # Create prompt
    prompt = f"""Based on the following context, please answer the question. If the answer cannot be found in the context, say "I don't have enough information to answer that question."

Context:
{context}

Question: {query}

Answer:"""
    
    # Generate response
    response = openai_client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=500,
        temperature=0.3
    )
    
    return response.choices[0].message.content

def ask_question(query, k=5):
    """Main RAG function - retrieve and generate"""
    print(f"Question: {query}")
    print("-" * 50)
    
    # Initialize system
    index, openai_client = initialize_rag_system()
    
    # Retrieve relevant chunks
    print("🔍 Retrieving relevant information...")
    relevant_chunks = retrieve_relevant_chunks(query, index, openai_client, k)
    
    # Display retrieved chunks
    print(f"📄 Found {len(relevant_chunks)} relevant chunks:")
    for i, chunk in enumerate(relevant_chunks, 1):
        print(f"  {i}. Score: {chunk['score']:.4f} | Source: {chunk['source']}")
        print(f"     Preview: {chunk['text'][:100]}...")
    
    print("\n🤖 Generating answer...")
    
    # Generate answer
    answer = generate_answer(query, relevant_chunks, openai_client)
    
    print(f"\n✅ Answer:\n{answer}")
    return answer

def interactive_qa():
    """Interactive Q&A session"""
    print("=== RAG Question-Answering System ===")
    print("Ask questions about the Techchorp Report")
    print("Type 'quit' to exit\n")
    
    while True:
        query = input("🤔 Your question: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not query:
            continue
            
        try:
            ask_question(query)
            print("\n" + "="*60 + "\n")
        except Exception as e:
            print(f"❌ Error: {e}")

def main():
    """Main function"""
    print("RAG Pipeline Options:")
    print("1. Interactive Q&A")
    print("2. Single question mode")
    
    choice = input("\nChoose option (1 or 2): ").strip()
    
    if choice == "1":
        interactive_qa()
    elif choice == "2":
        query = input("Enter your question: ").strip()
        if query:
            ask_question(query)
    else:
        print("Invalid choice. Running interactive mode...")
        interactive_qa()

if __name__ == "__main__":
    main()
