"""
HTTP Worker Server - runs inside Docker container.
Accepts POST requests to /query and runs Claude Agent SDK sessions.
"""

import asyncio
import json
import os
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs

from claude_agent_sdk import ClaudeSDKClient, ResultMessage
from claude_agent_sdk.types import ClaudeAgentOptions

# Semaphore to limit concurrent sessions per container
MAX_CONCURRENT_PER_CONTAINER = int(os.environ.get("MAX_CONCURRENT", "2"))
semaphore = asyncio.Semaphore(MAX_CONCURRENT_PER_CONTAINER)


async def run_session(session_id: int, prompt: str) -> dict:
    """Run a single Claude Agent SDK session."""
    async with semaphore:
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
        
        response_text = ""
        usage = {}
        
        try:
            await client.query(prompt)
            
            async for message in client.receive_response():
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
            "has_zero_tokens": output_tokens == 0,
            "output_tokens": output_tokens,
            "container_id": os.environ.get("CONTAINER_ID", "unknown"),
        }


class RequestHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path == "/query":
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                data = json.loads(post_data.decode('utf-8'))
                session_id = data.get("session_id", 0)
                prompt = data.get("prompt", "Hello")
                
                # Run async session in event loop
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                result = loop.run_until_complete(run_session(session_id, prompt))
                loop.close()
                
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(result).encode('utf-8'))
                
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
        
        elif self.path == "/health":
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "healthy"}).encode('utf-8'))
        
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "healthy"}).encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()
    
    def log_message(self, format, *args):
        print(f"[Worker] {args[0]}")


def main():
    port = int(os.environ.get("PORT", "8080"))
    server = HTTPServer(('0.0.0.0', port), RequestHandler)
    print(f"Worker server starting on port {port}")
    print(f"Max concurrent sessions: {MAX_CONCURRENT_PER_CONTAINER}")
    server.serve_forever()


if __name__ == "__main__":
    main()
