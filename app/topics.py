"""Cheap topic check, used before anything is sent to the LLM."""
import re


_AI_ACRONYMS = re.compile(r"\b(AI|AGI|ML|RAG|MCP|RLHF|CUDA)\b")
_AI_WORDS = re.compile(
    r"\b(llms?|gpt|chatgpt|openai|anthropic|claude|gemini|deepmind|gemma|llama|mistral|qwen"
    r"|deepseek|hugging ?face|ollama|vllm|codex|copilot|pytorch|transformers?|diffusion"
    r"|(machine|deep|reinforcement) learning|neural|(language|foundation|open[- ]weights?) models?"
    r"|fine[- ]?tun(e|ed|ing)|embeddings?|inference|agentic|(coding|autonomous) agents?"
    r"|artificial intelligence|prompt injection)\b",
    re.IGNORECASE,
)


def is_about_ai(text: str) -> bool:
    return bool(_AI_ACRONYMS.search(text) or _AI_WORDS.search(text))
