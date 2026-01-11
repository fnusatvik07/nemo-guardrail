# Simple NeMo Guardrails Demo

Basic setup for NeMo Guardrails with OpenAI GPT-4. Start simple and add Colang flows gradually.

## Files

- `simple_guardrails.py` - Main demo file with guardrails enabled
- `config/config.yml` - Minimal NeMo Guardrails configuration  
- `config/flows.co` - Empty Colang flows file (add your flows here)
- `.env` - OpenAI API key

## Setup

1. Install dependencies:
   ```bash
   pip install -e .
   ```

2. Run the demo:
   ```bash
   python simple_guardrails.py
   ```

## Configuration

`config/config.yml` contains minimal setup:
```yaml
models:
  - type: main
    engine: openai
    model: gpt-4

colang_version: "1.0"
```

`config/flows.co` is empty - add your Colang flows here gradually as you learn.

## Usage

The demo provides a simple chat interface using NeMo Guardrails. Start chatting and gradually add flows to `config/flows.co` to see how they affect the conversation.
