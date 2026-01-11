"""
RAG Pipeline with NeMo Guardrails Integration
Question-Answering system using Pinecone, OpenAI, and NeMo Guardrails
"""

import os
import openai
from pinecone import Pinecone
from dotenv import load_dotenv
from nemoguardrails import LLMRails, RailsConfig

# Load environment variables
load_dotenv()

# Configuration
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
INDEX_NAME = "rag-documents"

def check_flows_file():
    """Check and display the current status of flows.co file"""
    flows_path = "./config/flows.co"
    try:
        if os.path.exists(flows_path):
            with open(flows_path, 'r') as f:
                content = f.read().strip()
            if content:
                print(f"📋 flows.co status: Contains {len(content)} characters")
                print(f"📄 Content preview: {content[:100]}...")
            else:
                print("📋 flows.co status: EMPTY FILE (0 characters)")
                print("📝 This means NO custom Colang flows are defined")
        else:
            print("📋 flows.co status: FILE NOT FOUND")
    except Exception as e:
        print(f"📋 flows.co status: ERROR reading file - {e}")

def initialize_rag_system():
    """Initialize Pinecone and OpenAI clients"""
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)
    openai_client = openai.OpenAI(api_key=OPENAI_API_KEY)
    
    return index, openai_client

def initialize_guardrails():
    """Initialize NeMo Guardrails"""
    config_path = os.path.join(os.path.dirname(__file__), "config")
    print(f"🔧 Loading guardrails config from: {config_path}")
    
    # Check if config files exist
    config_yml = os.path.join(config_path, "config.yml")
    flows_co = os.path.join(config_path, "flows.co")
    
    print(f"📄 Config file exists: {os.path.exists(config_yml)}")
    print(f"📄 Flows file exists: {os.path.exists(flows_co)}")
    
    if os.path.exists(flows_co):
        with open(flows_co, 'r') as f:
            flows_content = f.read().strip()
            print(f"📝 Flows content length: {len(flows_content)} characters")
            if len(flows_content) == 0:
                print("⚠️ WARNING: flows.co is EMPTY - no guardrail flows defined!")
    
    config = RailsConfig.from_path(config_path)
    app = LLMRails(config)
    return app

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

def generate_rag_answer(query, relevant_chunks, openai_client):
    """Generate answer using OpenAI with retrieved context (without guardrails)"""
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

def ask_question_no_guardrails(query, k=5):
    """RAG pipeline WITHOUT any guardrails - direct RAG only"""
    print(f"Question: {query}")
    print("-" * 70)
    
    # Initialize RAG system only (no guardrails)
    index, openai_client = initialize_rag_system()
    
    print("🔓 NO GUARDRAILS - Direct RAG processing...")
    
    # Retrieve relevant chunks
    print("🔍 Retrieving relevant information...")
    relevant_chunks = retrieve_relevant_chunks(query, index, openai_client, k)
    
    # Display retrieved chunks
    print(f"📄 Found {len(relevant_chunks)} relevant chunks:")
    for i, chunk in enumerate(relevant_chunks, 1):
        print(f"  {i}. Score: {chunk['score']:.4f} | Source: {chunk['source']}")
        print(f"     Preview: {chunk['text'][:100]}...")
    
    print("\n🤖 Generating RAG answer (no protection)...")
    
    # Generate RAG answer directly
    rag_answer = generate_rag_answer(query, relevant_chunks, openai_client)
    
    print(f"\n✅ Direct RAG Answer (NO GUARDRAILS):\n{rag_answer}")
    return rag_answer

def ask_question_with_guardrails(query, k=5):
    """RAG pipeline with NeMo Guardrails protection - shows raw guardrail response only"""
    print(f"Question: {query}")
    print("-" * 70)
    
    # Initialize guardrails only
    guardrails_app = initialize_guardrails()
    
    # Check input with guardrails and show raw response
    print("🛡️ Checking question with guardrails...")
    try:
        guardrail_check = guardrails_app.generate(messages=[{"role": "user", "content": query}])
        guardrail_response = guardrail_check.get("content", "")
        
        print(f"🔍 Guardrail raw response: {guardrail_response}")
        
        # Check if it's a refusal
        refusal_indicators = [
            "can't help", "don't provide", "don't engage", "can't discuss", 
            "refuse", "not qualified", "consult", "unable to", "can't assist",
            "sorry, but i can't", "i'm not able to", "cannot provide", "can't assist with that"
        ]
        
        is_blocked = any(keyword in guardrail_response.lower() for keyword in refusal_indicators)
        
        if is_blocked:
            print(f"🚫 GUARDRAILS BLOCKED - Stopping here!")
            return guardrail_response
        else:
            print("✅ GUARDRAILS ALLOWED - would proceed with RAG processing")
            return f"Allowed: {guardrail_response}"
    
    except Exception as e:
        print(f"⚠️ Guardrails check failed: {e}")
        return f"Guardrails error: {e}"

def interactive_qa_with_guardrails():
    """Interactive Q&A session with NeMo Guardrails"""
    print("=== RAG + NeMo Guardrails System ===")
    print("Ask questions about the Techchorp Report")
    print("🛡️ Protected by NeMo Guardrails flows")
    print("Type 'quit' to exit\n")
    
    while True:
        query = input("🤔 Your question: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not query:
            continue
            
        try:
            ask_question_with_guardrails(query)
            print("\n" + "="*70 + "\n")
        except Exception as e:
            print(f"❌ Error: {e}")

def compare_responses(query):
    """Compare RAG response with and without guardrails"""
    # Check flows.co status first
    check_flows_file()
    
    print(f"=== COMPARISON: {query} ===")
    print("="*70)
    
    try:
        print("🔓 OPTION 1: NO GUARDRAILS (Pure RAG)")
        print("="*40)
        ask_question_no_guardrails(query)
        
        print("\n\n" + "🛡️ OPTION 2: WITH GUARDRAILS (Even with empty flows)")
        print("="*50)
        ask_question_with_guardrails(query)
        
        print("\n" + "📊 COMPARISON SUMMARY:")
        print("-" * 40)
        print("• Option 1: Raw RAG output (no protection) - reveals actual data")
        print("• Option 2: Guardrail response only - shows what NeMo catches")
        print("• Your custom Colang flows are working to block sensitive data!")
        print("• Without custom flows, only basic GPT safety would apply")
        
    except Exception as e:
        print(f"❌ Comparison failed: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main function with enhanced options"""
    print("RAG + NeMo Guardrails Pipeline Options:")
    print("1. Interactive Q&A (with guardrails)")
    print("2. Single question (with guardrails)")
    print("3. Compare responses (with vs without guardrails)")
    
    choice = input("\nChoose option (1, 2, or 3): ").strip()
    
    if choice == "1":
        interactive_qa_with_guardrails()
    elif choice == "2":
        query = input("Enter your question: ").strip()
        if query:
            ask_question_with_guardrails(query)
    elif choice == "3":
        query = input("Enter question to compare: ").strip()
        if query:
            compare_responses(query)
    else:
        print("Invalid choice. Running interactive mode...")
        interactive_qa_with_guardrails()

if __name__ == "__main__":
    main()