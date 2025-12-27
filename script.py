"""
Claude SDK Zero-Token Bug - Subprocess Isolation Test

Spawns each session in a completely fresh Python process to test
whether full process isolation prevents the zero-token bug.

Usage:
    python script.py

Strategies available (change ACTIVE_STRATEGY):
    - SUBPROCESS: Full process isolation via subprocess (uses CLI)
    - SUBPROCESS_RETRY: Subprocess + retry on failure (uses CLI)
    - DIRECT_API: Direct Anthropic API (bypasses CLI entirely)
    - COMBINED: Previous combined strategy for comparison
"""

import asyncio
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Any

from decouple import config

# Set API key for in-process strategies
ANTHROPIC_API_KEY = config('ANTHROPIC_API_KEY')
os.environ['ANTHROPIC_API_KEY'] = ANTHROPIC_API_KEY

# Configuration
NUM_CONCURRENT = 10
MAX_RETRY_ATTEMPTS = 10

# Path to Python and session scripts
PYTHON_EXE = os.path.join(os.path.dirname(__file__), "venv", "Scripts", "python.exe")
SINGLE_SESSION_SCRIPT = os.path.join(os.path.dirname(__file__), "single_session.py")
SINGLE_SESSION_DIRECT_SCRIPT = os.path.join(os.path.dirname(__file__), "single_session_direct.py")


class Strategy(Enum):
    SUBPROCESS = "subprocess"
    SUBPROCESS_RETRY = "subprocess_retry"
    DIRECT_API = "direct_api"  # Bypasses CLI entirely
    COMBINED = "combined"  # Previous strategy for comparison


ACTIVE_STRATEGY = Strategy.DIRECT_API


@dataclass
class SessionResult:
    session_id: int
    response_text: str
    usage: dict
    message_types: list
    has_zero_tokens: bool
    attempts: int = 1
    error: str | None = None
    
    @property
    def output_tokens(self) -> int:
        return self.usage.get('output_tokens', 0)


# =============================================================================
# Subprocess Strategy
# =============================================================================
def run_subprocess_sync(session_id: int, a: int, b: int) -> dict:
    """Run a session in a completely separate Python process."""
    try:
        result = subprocess.run(
            [PYTHON_EXE, SINGLE_SESSION_SCRIPT, str(session_id), str(a), str(b)],
            capture_output=True,
            text=True,
            timeout=120,  # 2 minute timeout
            cwd=os.path.dirname(__file__),
        )
        
        if result.returncode != 0:
            return {
                "session_id": session_id,
                "error": f"Process exited with code {result.returncode}: {result.stderr}",
                "has_zero_tokens": True,
                "usage": {},
                "response_text": "",
                "message_types": [],
            }
        
        return json.loads(result.stdout)
    
    except subprocess.TimeoutExpired:
        return {
            "session_id": session_id,
            "error": "Subprocess timeout",
            "has_zero_tokens": True,
            "usage": {},
            "response_text": "",
            "message_types": [],
        }
    except json.JSONDecodeError as e:
        return {
            "session_id": session_id,
            "error": f"JSON decode error: {e}",
            "has_zero_tokens": True,
            "usage": {},
            "response_text": "",
            "message_types": [],
        }
    except Exception as e:
        return {
            "session_id": session_id,
            "error": str(e),
            "has_zero_tokens": True,
            "usage": {},
            "response_text": "",
            "message_types": [],
        }


async def run_subprocess_async(session_id: int, a: int, b: int) -> SessionResult:
    """Run subprocess in thread pool to avoid blocking."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, run_subprocess_sync, session_id, a, b)
    
    return SessionResult(
        session_id=result.get("session_id", session_id),
        response_text=result.get("response_text", ""),
        usage=result.get("usage", {}),
        message_types=result.get("message_types", []),
        has_zero_tokens=result.get("has_zero_tokens", True),
        error=result.get("error"),
    )


async def run_subprocess_with_retry(
    session_id: int, 
    a: int, 
    b: int, 
    max_attempts: int = MAX_RETRY_ATTEMPTS
) -> SessionResult:
    """Run subprocess with retry on zero tokens."""
    for attempt in range(1, max_attempts + 1):
        result = await run_subprocess_async(session_id, a, b)
        result.attempts = attempt
        
        if not result.has_zero_tokens and not result.error:
            return result
        
        if result.error:
            print(f"  ⚠️ Session {session_id} error on attempt {attempt}: {result.error}")
        else:
            print(f"  ⚠️ Session {session_id} got zero tokens on attempt {attempt}, retrying...")
    
    return result


# =============================================================================
# Combined Strategy (from previous implementation, for comparison)
# =============================================================================
async def run_combined_strategy(tasks_data: list[tuple[int, int, int]]) -> list[SessionResult]:
    """Previous combined strategy using in-process isolation."""
    import tempfile
    from claude_agent_sdk import ClaudeSDKClient, ResultMessage
    from claude_agent_sdk.types import ClaudeAgentOptions
    
    with tempfile.TemporaryDirectory() as temp_dir:
        async def run_session(sid: int, a: int, b: int) -> SessionResult:
            session_dir = os.path.join(temp_dir, f"session_{sid}")
            os.makedirs(session_dir, exist_ok=True)
            
            for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
                options = ClaudeAgentOptions(
                    include_partial_messages=True,
                    cwd=session_dir,
                    env={
                        "HOME": session_dir,
                        "USERPROFILE": session_dir,
                        "CLAUDE_CONFIG_DIR": session_dir,
                    },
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
                    await client.query(f"Session {sid}: What is {a} + {b}? Answer briefly.")
                    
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
                has_zero_tokens = output_tokens == 0
                
                if not has_zero_tokens:
                    return SessionResult(
                        session_id=sid,
                        response_text=response_text,
                        usage=usage,
                        message_types=all_messages,
                        has_zero_tokens=False,
                        attempts=attempt,
                    )
                
                print(f"  ⚠️ Session {sid} got zero tokens on attempt {attempt}, retrying...")
            
            return SessionResult(
                session_id=sid,
                response_text=response_text,
                usage=usage,
                message_types=all_messages,
                has_zero_tokens=True,
                attempts=MAX_RETRY_ATTEMPTS,
            )
        
        tasks = [run_session(sid, a, b) for sid, a, b in tasks_data]
        return await asyncio.gather(*tasks)


# =============================================================================
# Direct API Strategy (bypasses CLI entirely)
# =============================================================================
def run_direct_api_sync(session_id: int, a: int, b: int) -> dict:
    """Run a session using direct Anthropic API in subprocess."""
    try:
        result = subprocess.run(
            [PYTHON_EXE, SINGLE_SESSION_DIRECT_SCRIPT, str(session_id), str(a), str(b)],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=os.path.dirname(__file__),
        )
        
        if result.returncode != 0:
            return {
                "session_id": session_id,
                "error": f"Process exited with code {result.returncode}: {result.stderr}",
                "has_zero_tokens": True,
                "usage": {},
                "response_text": "",
            }
        
        return json.loads(result.stdout)
    
    except Exception as e:
        return {
            "session_id": session_id,
            "error": str(e),
            "has_zero_tokens": True,
            "usage": {},
            "response_text": "",
        }


async def run_direct_api_async(session_id: int, a: int, b: int) -> SessionResult:
    """Run direct API call in subprocess."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, run_direct_api_sync, session_id, a, b)
    
    return SessionResult(
        session_id=result.get("session_id", session_id),
        response_text=result.get("response_text", ""),
        usage=result.get("usage", {}),
        message_types=[],  # Direct API doesn't have message types
        has_zero_tokens=result.get("has_zero_tokens", True),
        error=result.get("error"),
    )


async def run_direct_api(tasks_data: list[tuple[int, int, int]]) -> list[SessionResult]:
    """Run all sessions using direct Anthropic API (no CLI)."""
    tasks = [run_direct_api_async(sid, a, b) for sid, a, b in tasks_data]
    return await asyncio.gather(*tasks)


# =============================================================================
# Strategy Runners
# =============================================================================
async def run_subprocess(tasks_data: list[tuple[int, int, int]]) -> list[SessionResult]:
    """Run all sessions as subprocesses (no retry)."""
    tasks = [run_subprocess_async(sid, a, b) for sid, a, b in tasks_data]
    return await asyncio.gather(*tasks)


async def run_subprocess_retry(tasks_data: list[tuple[int, int, int]]) -> list[SessionResult]:
    """Run all sessions as subprocesses with retry."""
    tasks = [run_subprocess_with_retry(sid, a, b) for sid, a, b in tasks_data]
    return await asyncio.gather(*tasks)


# =============================================================================
# Main
# =============================================================================
async def main():
    print(f"Claude SDK Zero-Token Bug - Subprocess Isolation Test")
    print(f"=" * 60)
    print(f"Strategy: {ACTIVE_STRATEGY.value}")
    print(f"Running {NUM_CONCURRENT} concurrent sessions...")
    print()
    
    # Verify subprocess script exists
    if ACTIVE_STRATEGY in (Strategy.SUBPROCESS, Strategy.SUBPROCESS_RETRY):
        if not os.path.exists(SINGLE_SESSION_SCRIPT):
            print(f"❌ Error: {SINGLE_SESSION_SCRIPT} not found!")
            return
        if not os.path.exists(PYTHON_EXE):
            print(f"❌ Error: {PYTHON_EXE} not found!")
            return
    
    if ACTIVE_STRATEGY == Strategy.DIRECT_API:
        if not os.path.exists(SINGLE_SESSION_DIRECT_SCRIPT):
            print(f"❌ Error: {SINGLE_SESSION_DIRECT_SCRIPT} not found!")
            return
    
    # Prepare task data
    tasks_data = [(i, i, i+1) for i in range(NUM_CONCURRENT)]
    
    # Run with selected strategy
    strategy_runners = {
        Strategy.SUBPROCESS: run_subprocess,
        Strategy.SUBPROCESS_RETRY: run_subprocess_retry,
        Strategy.DIRECT_API: run_direct_api,
        Strategy.COMBINED: run_combined_strategy,
    }
    
    runner = strategy_runners[ACTIVE_STRATEGY]
    results: list[SessionResult] = await runner(tasks_data)
    
    # Report results
    zero_token_count = 0
    error_count = 0
    total_attempts = 0
    
    for r in sorted(results, key=lambda x: x.session_id):
        status = "❌ ZERO TOKENS" if r.has_zero_tokens else "✔️"
        attempts_str = f" (attempts: {r.attempts})" if r.attempts > 1 else ""
        total_attempts += r.attempts
        
        if r.error:
            error_count += 1
            print(f"Session {r.session_id}: ❌ ERROR{attempts_str}")
            print(f"  Error: {r.error}")
        elif r.has_zero_tokens:
            zero_token_count += 1
            print(f"\nSession {r.session_id}: {status}{attempts_str}")
            print(f"  Response text: '{r.response_text[:80]}...' ({len(r.response_text)} chars)")
            print(f"  Usage: {r.usage}")
            print(f"  Message types: {r.message_types}")
        else:
            types_str = ", ".join(f"{t}" for t in set(r.message_types))
            print(f"Session {r.session_id}: {status} (output_tokens={r.output_tokens}){attempts_str} | Types: {types_str}")
    
    print()
    print("=" * 60)
    print(f"Strategy: {ACTIVE_STRATEGY.value}")
    print(f"Summary: {zero_token_count}/{NUM_CONCURRENT} sessions had zero output_tokens")
    print(f"Errors: {error_count}")
    print(f"Total API calls: {total_attempts} (retries: {total_attempts - NUM_CONCURRENT})")
    print()
    
    if zero_token_count > 0 or error_count > 0:
        print("❌ Issues detected")
    else:
        print("✅ SUCCESS: All sessions had valid token usage counts!")


if __name__ == "__main__":
    asyncio.run(main())
