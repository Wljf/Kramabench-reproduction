"""DeepSeek API settings shared by the benchmark and baseline systems."""

import os
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv


load_dotenv(Path(__file__).with_name(".env"))
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")


def deepseek_client():
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("Set DEEPSEEK_API_KEY before running a model-backed evaluation")
    return OpenAI(api_key=key, base_url=DEEPSEEK_BASE_URL)


def deepseek_smolagents_model():
    from systems.smolagents.smolagents_lib.models import OpenAIServerModel

    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("Set DEEPSEEK_API_KEY before running a model-backed evaluation")
    return OpenAIServerModel(
        model_id="deepseek-flash", api_key=key, api_base=DEEPSEEK_BASE_URL,
        max_completion_tokens=8192, extra_body={"thinking": {"type": "disabled"}},
        custom_role_conversions={"tool-call": "assistant", "tool-response": "user"},
    )
