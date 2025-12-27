"""
Test client for Docker load-balanced workers.

Usage:
    1. Start workers: docker-compose up --build
    2. Run tests: python test_loadbalancer.py
"""

import asyncio
import json
import aiohttp
from dataclasses import dataclass


# Configuration
LOAD_BALANCER_URL = "http://localhost:8080/query"
NUM_CONCURRENT = 10


@dataclass
class SessionResult:
    session_id: int
    response_text: str
    usage: dict
    has_zero_tokens: bool
    container_id: str = "unknown"
    error: str | None = None
    
    @property
    def output_tokens(self) -> int:
        return self.usage.get('output_tokens', 0)


async def run_session(session: aiohttp.ClientSession, session_id: int, a: int, b: int) -> SessionResult:
    """Send request to load balancer."""
    payload = {
        "session_id": session_id,
        "prompt": f"Session {session_id}: What is {a} + {b}? Answer briefly."
    }
    
    try:
        async with session.post(LOAD_BALANCER_URL, json=payload, timeout=120) as resp:
            if resp.status == 200:
                data = await resp.json()
                return SessionResult(
                    session_id=data.get("session_id", session_id),
                    response_text=data.get("response_text", ""),
                    usage=data.get("usage", {}),
                    has_zero_tokens=data.get("has_zero_tokens", True),
                    container_id=data.get("container_id", "unknown"),
                )
            else:
                error_text = await resp.text()
                return SessionResult(
                    session_id=session_id,
                    response_text="",
                    usage={},
                    has_zero_tokens=True,
                    error=f"HTTP {resp.status}: {error_text}"
                )
    except Exception as e:
        return SessionResult(
            session_id=session_id,
            response_text="",
            usage={},
            has_zero_tokens=True,
            error=str(e)
        )


async def main():
    print(f"Docker Load Balancer Test")
    print(f"=" * 60)
    print(f"Load balancer: {LOAD_BALANCER_URL}")
    print(f"Running {NUM_CONCURRENT} concurrent sessions...")
    print()
    
    async with aiohttp.ClientSession() as session:
        tasks = [run_session(session, i, i, i+1) for i in range(NUM_CONCURRENT)]
        results = await asyncio.gather(*tasks)
    
    # Report results
    zero_token_count = 0
    error_count = 0
    container_counts = {}
    
    for r in sorted(results, key=lambda x: x.session_id):
        # Track container distribution
        container_counts[r.container_id] = container_counts.get(r.container_id, 0) + 1
        
        if r.error:
            error_count += 1
            print(f"Session {r.session_id}: ❌ ERROR [{r.container_id}]")
            print(f"  Error: {r.error}")
        elif r.has_zero_tokens:
            zero_token_count += 1
            print(f"Session {r.session_id}: ❌ ZERO TOKENS [{r.container_id}]")
            print(f"  Response: '{r.response_text[:50]}...'")
        else:
            print(f"Session {r.session_id}: ✔️ (output_tokens={r.output_tokens}) [{r.container_id}]")
    
    print()
    print("=" * 60)
    print(f"Summary: {zero_token_count}/{NUM_CONCURRENT} had zero tokens")
    print(f"Errors: {error_count}")
    print(f"Container distribution: {container_counts}")
    print()
    
    if zero_token_count == 0 and error_count == 0:
        print("✅ SUCCESS: Load balancing eliminated the bug!")
    else:
        print("❌ Issues still detected")


if __name__ == "__main__":
    asyncio.run(main())
