"""
Single session runner using DIRECT Anthropic API (no CLI).
This bypasses the Claude Agent SDK entirely to test if the bug is CLI-specific.

Usage:
    python single_session_direct.py <session_id> <a> <b>
"""

import asyncio
import json
import sys
from decouple import config

from anthropic import AsyncAnthropic

# API key
ANTHROPIC_API_KEY = config('ANTHROPIC_API_KEY')


async def run_session(session_id: int, a: int, b: int) -> dict:
    """Run a single session using direct Anthropic API."""
    client = AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
    
    try:
        response = await client.messages.create(
            model="claude-3-5-haiku-latest",
            max_tokens=100,
            messages=[
                {
                    "role": "user",
                    "content": f"Session {session_id}: What is {a} + {b}? Answer briefly."
                }
            ]
        )
        
        # Extract response text
        response_text = ""
        for block in response.content:
            if hasattr(block, 'text'):
                response_text += block.text
        
        # Usage is always present with direct API
        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }
        
        return {
            "session_id": session_id,
            "response_text": response_text,
            "usage": usage,
            "has_zero_tokens": response.usage.output_tokens == 0,
            "output_tokens": response.usage.output_tokens,
            "model": response.model,
        }
    
    except Exception as e:
        return {
            "session_id": session_id,
            "error": str(e),
            "has_zero_tokens": True,
            "usage": {},
            "response_text": "",
        }


def main():
    if len(sys.argv) != 4:
        print(json.dumps({"error": "Usage: python single_session_direct.py <session_id> <a> <b>"}))
        sys.exit(1)
    
    session_id = int(sys.argv[1])
    a = int(sys.argv[2])
    b = int(sys.argv[3])
    
    try:
        result = asyncio.run(run_session(session_id, a, b))
        print(json.dumps(result))
    except Exception as e:
        print(json.dumps({"error": str(e), "session_id": session_id}))
        sys.exit(1)


if __name__ == "__main__":
    main()
