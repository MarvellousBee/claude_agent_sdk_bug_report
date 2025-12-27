"""
Single session runner - designed to be called as a subprocess.
Outputs JSON result to stdout.

Usage:
    python single_session.py <session_id> <a> <b>
"""

import asyncio
import json
import os
import sys
from decouple import config

from claude_agent_sdk import ClaudeSDKClient, ResultMessage
from claude_agent_sdk.types import ClaudeAgentOptions

# Set API key
ANTHROPIC_API_KEY = config('ANTHROPIC_API_KEY')
os.environ['ANTHROPIC_API_KEY'] = ANTHROPIC_API_KEY


async def run_session(session_id: int, a: int, b: int) -> dict:
    """Run a single session and return result as dict."""
    options = ClaudeAgentOptions(
        include_partial_messages=True,
        settings=json.dumps({
            "permissions": {},
            "hasCompletedOnboarding": True,
        }),
        setting_sources=[],
    )
    
    client = ClaudeSDKClient(options=options)
    await client.connect()
    await client.set_model("claude-haiku-4-5")
    
    all_messages = []
    response_text = ""
    usage = {}
    
    try:
        await client.query(f"Session {session_id}: What is {a} + {b}? Answer briefly.")
        
        async for message in client.receive_response():
            msg_type = type(message).__name__
            all_messages.append(msg_type)
            
            if hasattr(message, 'content') and isinstance(message.content, list):
                for block in message.content:
                    if hasattr(block, 'text'):
                        response_text += block.text
            
            if isinstance(message, ResultMessage):
                usage = message.usage or {}
    
    finally:
        await client.disconnect()
    
    output_tokens = usage.get('output_tokens', 0)
    
    return {
        "session_id": session_id,
        "response_text": response_text,
        "usage": usage,
        "message_types": all_messages,
        "has_zero_tokens": output_tokens == 0,
        "output_tokens": output_tokens,
    }


def main():
    if len(sys.argv) != 4:
        print(json.dumps({"error": "Usage: python single_session.py <session_id> <a> <b>"}))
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
