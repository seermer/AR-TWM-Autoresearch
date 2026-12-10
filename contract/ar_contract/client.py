"""Socket clients use localhost: httpx for model calls, httpx2 for MCP.
Model replies retain reasoning; the gateway owns retries and tool reads allow long operations."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import httpx2
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

MCP_TIMEOUT_S = 14400.0


def socket_dir() -> str:
    return os.environ.get("AR_SOCKET_DIR", "/run/ar")


def token() -> str:
    return os.environ.get("AR_TOKEN", "")


def default_model() -> str:
    return os.environ.get("AR_DEFAULT_MODEL", "mock-model")


def reasoning_of(message: dict) -> str | None:
    """A Chat Completions message's reasoning: `reasoning` (OpenAI's field), or `reasoning_content`
    only when `reasoning` is empty. None when the message has neither. The same rule for every
    provider: no provider-specific fields."""
    if "reasoning" not in message and "reasoning_content" not in message:
        return None
    return message.get("reasoning") or message.get("reasoning_content") or ""


def reasoning_field(message: dict) -> str:
    """The field `reasoning_of` read: a provider wants its reasoning back under the name it used."""
    return "reasoning" if message.get("reasoning") or "reasoning_content" not in message else "reasoning_content"


class ReasoningChatOpenAI(ChatOpenAI):
    """Round-trip Chat Completions reasoning in additional_kwargs['reasoning'] and outgoing assistant messages,
    under the field the reply carried it in (additional_kwargs['reasoning_field'])."""

    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        raw = response if isinstance(response, dict) else response.model_dump()
        for generation, choice in zip(result.generations, raw.get("choices") or []):
            message = choice.get("message") or {}
            reasoning = reasoning_of(message)
            if reasoning is not None:
                generation.message.additional_kwargs["reasoning"] = reasoning
                generation.message.additional_kwargs["reasoning_field"] = reasoning_field(message)
        return result

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        # payload["messages"] is built one-to-one from these messages
        for message, sent in zip(self._convert_input(input_).to_messages(), payload.get("messages", [])):
            if isinstance(message, AIMessage) and "reasoning" in message.additional_kwargs:
                field = message.additional_kwargs.get("reasoning_field", "reasoning")
                sent[field] = message.additional_kwargs["reasoning"]
        return payload


def chat_model(model: str | None = None, role: str | None = None, **kwargs) -> ReasoningChatOpenAI:
    """A chat model bound to the gateway over the socket; `role` labels its conversations."""
    sock = os.path.join(socket_dir(), "gateway.sock")
    return ReasoningChatOpenAI(model=model or default_model(), base_url="http://localhost/v1",
                               api_key=token(), use_responses_api=False, max_retries=0,
                               http_client=httpx.Client(transport=httpx.HTTPTransport(uds=sock),
                                                        timeout=None),
                               http_async_client=httpx.AsyncClient(
                                   transport=httpx.AsyncHTTPTransport(uds=sock), timeout=None),
                               **({"default_headers": {"X-AR-Role": role}} if role else {}), **kwargs)


@asynccontextmanager
async def mcp_session(sockets: str | Path | None = None, auth_token: str | None = None):
    """An initialized MCP ClientSession on the kernel tool server."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    sock = os.path.join(str(sockets or socket_dir()), "tools.sock")
    client = httpx2.AsyncClient(transport=httpx2.AsyncHTTPTransport(uds=sock),
                                headers={"Authorization": f"Bearer {auth_token or token()}"},
                                timeout=MCP_TIMEOUT_S)
    async with client, streamable_http_client("http://localhost/mcp", http_client=client) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=MCP_TIMEOUT_S) as session:
            await session.initialize()
            yield session
