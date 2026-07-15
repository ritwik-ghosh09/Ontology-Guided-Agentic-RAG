from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Type, TypeVar, Union

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

# Load environment variables from the project .env file
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# Generic TypeVar so chat_completions_api can return a typed Pydantic instance
T = TypeVar("T", bound=BaseModel)


class StructuredResponse(BaseModel):
    """Base Pydantic model for structured LLM responses.

    Subclass this and define your fields to extract typed data from the API.
    Example::

        class MyResult(StructuredResponse):
            name: str
            score: float
            tags: list[str]

        result = api.chat_completions_api(..., response_model=MyResult)
    """


class FauLlmApi:
    def __init__(self):
        # Initialize client with private endpoint URL and API key
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url="https://hub.nhr.fau.de/api/llmgw/v1",
        )

        # Available models
        #revoked self.kimi       = "moonshot/Kimi-K2.6"                        # 1T  8x RTX Pro 6000 BSE (MoE)
        #revoked self.nemotron   = "NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4"   # 550B 8x RTX Pro 6000 BSE
        #revoked self.qwen36     = "Qwen/Qwen3.6-35B-A3B-FP8"                  # 35B  1x H100 (MoE)
        self.gemma4     = "RedHatAI/gemma-4-31B-it-FP8-block"         # 31B  1x H100 (MoE)
        self.mistral    = "mistralai/Mistral-Medium-3.5-128B"          # 128B 4x H100
        self.minimax    = "MiniMaxAI/MiniMax-M3-MXFP8"                # 440B 8x RTX Pro 6000 BSE (MoE)
        self.gptoss     = "gpt-oss-120b"                       # 120B 2x H100  (MoE)
        self.deepseekv4 = "deepseek-ai/DeepSeek-V4-Flash"             # 284B 4x H100  (MoE)

    def chat_completions_api(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        response_model: Optional[Type[T]] = None,
        timeout: Optional[float] = None,
    ) -> Union[str, T]:
        """Create a chat completion request.

        Args:
            model:          Model identifier (use one of the ``self.*`` constants).
            system_prompt:  System-role message.
            user_prompt:    User-role message.
            temperature:    Sampling temperature (default 0.1).
            response_model: Optional subclass of ``StructuredResponse``.  When
                            provided, the JSON schema is injected into the system
                            prompt and the response is parsed into a validated
                            instance of that model.
            timeout:        Optional per-request timeout in seconds. ``None``
                            (default) uses the client default; a float bounds
                            the wait so a stalled model can be failed over.

        Returns:
            ``str`` when *response_model* is ``None``, otherwise a validated
            instance of *response_model*.
        """
        if response_model is not None:
            schema = response_model.model_json_schema()
            system_prompt = (
                f"{system_prompt}\n\n"
                "Respond ONLY with a single valid JSON object that strictly matches "
                "the following JSON Schema. Output raw JSON — no markdown fences, "
                f"no explanations.\n\n{json.dumps(schema, indent=2)}"
            )

        create_kwargs: dict = {}
        if timeout is not None:
            # Per-request timeout so a hanging model can be detected and
            # (by callers) failed over instead of blocking indefinitely.
            create_kwargs["timeout"] = timeout

        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=temperature,
            **create_kwargs,
        )

        content = response.choices[0].message.content

        if response_model is not None:
            return response_model.model_validate_json(content)

        return content


def main():
    api = FauLlmApi()
    response = api.chat_completions_api(
        model=api.gptoss,
        system_prompt="You are a helpful assistant.",
        user_prompt="Who all qualified for FIFA 2026 Semi-finals CUp?",
    )
    print(response)


if __name__ == "__main__":
    main()