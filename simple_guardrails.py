"""
Simple NeMo Guardrails Demo
Basic setup with guardrails enabled - add flows gradually
"""

import os
from dotenv import load_dotenv
from nemoguardrails import LLMRails, RailsConfig

# Load environment variables
load_dotenv()

def main():
    """Simple chat with NeMo Guardrails"""
    # Setup guardrails configuration
    config_path = os.path.join(os.path.dirname(__file__), "config")
    config = RailsConfig.from_path(config_path)
    app = LLMRails(config)
    
    print("=== Simple NeMo Guardrails Chat ===")
    print("Type 'quit' to exit\n")
    
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        
        try:
            # Generate response using guardrails
            response = app.generate(messages=[{"role": "user", "content": user_input}])
            assistant_message = response.get("content", "Sorry, I couldn't generate a response.")
            print(f"Assistant: {assistant_message}\n")
            
        except Exception as e:
            print(f"Error: {e}\n")

if __name__ == "__main__":
    main()