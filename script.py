"""
Minimal reproduction script for Claude SDK zero-token usage bug.

Issue: Under concurrent load, the SDK returns valid responses (ThinkingBlock, TextBlock)
but the ResultMessage.usage has all zeros (input_tokens, output_tokens, etc. all = 0).

The response text is correct, but token counting is broken.

Usage:
    pip install claude-agent-sdk python-decouple
    export ANTHROPIC_API_KEY=your_key
    python sdk_zero_tokens_repro.py

Expected: All sessions should have output_tokens > 0
Actual: Some sessions (especially later ones) have output_tokens = 0 despite valid response
"""

import asyncio
import os
from dataclasses import dataclass
from decouple import config

from claude_agent_sdk import ClaudeSDKClient, ResultMessage
from claude_agent_sdk.types import ClaudeAgentOptions

# Set API key
ANTHROPIC_API_KEY = config('ANTHROPIC_API_KEY')
os.environ['ANTHROPIC_API_KEY'] = ANTHROPIC_API_KEY

# Number of concurrent sessions to run
NUM_CONCURRENT = 10


@dataclass
class SessionResult:
    session_id: int
    response_text: str
    usage: dict
    all_messages: list
    has_zero_tokens: bool
    message_type_counts: dict = None
    
    def __post_init__(self):
        if self.message_type_counts is None:
            self.message_type_counts = self._count_message_types()
    
    def _count_message_types(self) -> dict:
        """Count occurrences of each message type."""
        counts = {}
        for msg in self.all_messages:
            msg_type = type(msg).__name__
            counts[msg_type] = counts.get(msg_type, 0) + 1
        return counts


async def run_single_session(session_id: int, a:int, b:int) -> SessionResult:
    """Run a single SDK session and return the result."""
    options = ClaudeAgentOptions(
        include_partial_messages=True,
    )
    
    client = ClaudeSDKClient(options=options)
    await client.connect()
    await client.set_model("claude-haiku-4-5")
    
    all_messages = []
    response_text = ""
    usage = {}
    
    try:
        # Send a simple query
        await client.query(f"Session {session_id}: What is {a} + {b}? Answer briefly.")
        
        async for message in client.receive_response():
            all_messages.append(message)
            
            # Collect response text from AssistantMessage
            if hasattr(message, 'content') and isinstance(message.content, list):
                for block in message.content:
                    if hasattr(block, 'text'):
                        response_text += block.text
            
            # Collect usage from ResultMessage
            if isinstance(message, ResultMessage):
                usage = message.usage or {}
    
    finally:
        await client.disconnect()
    
    output_tokens = usage.get('output_tokens', 0)
    has_zero_tokens = output_tokens == 0
    
    return SessionResult(
        session_id=session_id,
        response_text=response_text,
        usage=usage,
        all_messages=all_messages,
        has_zero_tokens=has_zero_tokens,
    )


async def main():
    print(f"Claude SDK Zero-Token Usage Bug Reproduction")
    print(f"=" * 60)
    print(f"Running {NUM_CONCURRENT} concurrent sessions...")
    print()
    
    # Run all sessions concurrently
    tasks = [run_single_session(i, i, i+1) for i in range(NUM_CONCURRENT)]
    results: list[SessionResult] = await asyncio.gather(*tasks)
    
    # Report results
    zero_token_count = 0
    for r in sorted(results, key=lambda x: x.session_id):
        output_tokens = r.usage['output_tokens']
        status = "❌ ZERO TOKENS" if r.has_zero_tokens else "✔️"
        
        # Format message type counts
        counts_str = ", ".join(f"{msg_type}: {count}" for msg_type, count in sorted(r.message_type_counts.items()))
        
        if r.has_zero_tokens:
            zero_token_count += 1
            print(f"\nSession {r.session_id}: {status}")
            print(f"  Response text: '{r.response_text[:80]}...' ({len(r.response_text)} chars)")
            print(f"  Usage: {r.usage}")
            print(f"  Message types: {counts_str}")
            print(f"  Messages received:")
            for i, msg in enumerate(r.all_messages):
                msg_type = type(msg).__name__
                if hasattr(msg, 'event'):
                    print(f"    [{i}] {msg_type} (StreamEvent)")
                elif isinstance(msg, ResultMessage):
                    print(f"    [{i}] {msg_type}: is_error={msg.is_error}, output_tokens={msg.usage.get('output_tokens', '?')}")
                else:
                    print(f"    [{i}] {msg_type}")
        else:
            print(f"Session {r.session_id}: {status} (output_tokens={output_tokens}) | Message types: {counts_str}")
    
    print()
    print("=" * 60)
    print(f"Summary: {zero_token_count}/{NUM_CONCURRENT} sessions had zero output_tokens")
    print()
    
    if zero_token_count > 0:
        print("BUG REPRODUCED: Some sessions returned valid response text but")
        print("ResultMessage.usage had output_tokens=0")
    else:
        print("BUG NOT REPRODUCED: All sessions had valid token usage counts")

if __name__ == "__main__":
    asyncio.run(main())
