# coding=utf-8
"""
AI 客户端模块

基于 LiteLLM 的统一 AI 模型接口
支持 100+ AI 提供商（OpenAI、DeepSeek、Gemini、Claude、国内模型等）
"""

import json
import os
from typing import Any, Dict, List

from litellm import completion

# AI 路由候选链（由 scripts/ai_router.py 写入环境变量 AI_ROUTER_CHAIN）
# 运行时某个模型额度用尽/调用失败时，自动顺延到下一个候选，最后兜底 DeepSeek 官方
_ROUTER_CHAIN = None
_ROUTER_INDEX = 0


def _get_router_chain():
    """惰性读取 AI_ROUTER_CHAIN 环境变量（JSON 列表）。"""
    global _ROUTER_CHAIN
    if _ROUTER_CHAIN is None:
        raw = (os.environ.get("AI_ROUTER_CHAIN") or "").strip()
        chain = []
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    chain = [c for c in parsed if isinstance(c, dict) and c.get("model")]
            except Exception as e:
                print(f"[AI] AI_ROUTER_CHAIN 解析失败，已忽略: {e}")
        _ROUTER_CHAIN = chain
    return _ROUTER_CHAIN


def _log_usage(response, label: str) -> None:
    """打印本次调用的 token 用量，便于核对各模型 1M 剩余额度。"""
    usage = getattr(response, "usage", None)
    if usage is None:
        return

    def _get(name: str):
        if isinstance(usage, dict):
            return usage.get(name)
        return getattr(usage, name, None)

    pt, ct, tt = _get("prompt_tokens"), _get("completion_tokens"), _get("total_tokens")
    if any(v is not None for v in (pt, ct, tt)):
        print(f"[AI] Token 用量（{label}）: 输入 {pt} / 输出 {ct} / 合计 {tt}")


class AIClient:
    """统一的 AI 客户端（基于 LiteLLM）"""

    def __init__(self, config: Dict[str, Any]):
        """
        初始化 AI 客户端

        Args:
            config: AI 配置字典
                - MODEL: 模型标识（格式: provider/model_name）
                - API_KEY: API 密钥
                - API_BASE: API 基础 URL（可选）
                - TEMPERATURE: 采样温度
                - MAX_TOKENS: 最大生成 token 数
                - TIMEOUT: 请求超时时间（秒）
                - NUM_RETRIES: 重试次数（可选）
                - FALLBACK_MODELS: 备用模型列表（可选）
                - EXTRA_PARAMS: 透传给 LiteLLM 的额外参数（可选），如
                  extra_headers、top_p、presence_penalty、stop 等
        """
        self.model = config.get("MODEL", "deepseek/deepseek-chat")
        self.api_key = config.get("API_KEY") or os.environ.get("AI_API_KEY", "")
        self.api_base = config.get("API_BASE", "")
        self.temperature = config.get("TEMPERATURE", 1.0)
        self.max_tokens = config.get("MAX_TOKENS", 5000)
        self.timeout = config.get("TIMEOUT", 120)
        self.num_retries = config.get("NUM_RETRIES", 2)
        self.fallback_models = config.get("FALLBACK_MODELS", [])
        # config.yaml 中 ai.extra_params 的透传参数（如自定义请求头）
        self.extra_params = config.get("EXTRA_PARAMS") or {}
        if not isinstance(self.extra_params, dict):
            print(
                f"[AI] 配置错误: ai.extra_params 应为字典，"
                f"当前为 {type(self.extra_params).__name__}，已忽略"
            )
            self.extra_params = {}

    def chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> str:
        """
        调用 AI 模型进行对话

        Args:
            messages: 消息列表，格式: [{"role": "system/user/assistant", "content": "..."}]
            **kwargs: 额外参数，会覆盖默认配置

        Returns:
            str: AI 响应内容

        Raises:
            Exception: API 调用失败时抛出异常
        """
        # 构建请求参数
        params = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "timeout": kwargs.get("timeout", self.timeout),
            "num_retries": kwargs.get("num_retries", self.num_retries),
        }

        # 添加 API Key
        if self.api_key:
            params["api_key"] = self.api_key

        # 添加 API Base（如果配置了）
        if self.api_base:
            params["api_base"] = self.api_base

        # 添加 max_tokens（如果配置了且不为 0）
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        if max_tokens and max_tokens > 0:
            params["max_tokens"] = max_tokens

        # 添加 fallback 模型（如果配置了）
        if self.fallback_models:
            params["fallbacks"] = self.fallback_models

        # 合并配置文件中的 extra_params（如自定义请求头 extra_headers），
        # 再用调用方 kwargs 覆盖；两者均不覆盖上方已确定的核心参数，
        # 因此未配置 extra_params 时行为与原先完全一致
        for key, value in {**self.extra_params, **kwargs}.items():
            if key not in params:
                params[key] = value

        # 调用 LiteLLM（若配置了 AI_ROUTER_CHAIN，额度用尽/调用失败会自动顺延下一个模型，最后兜底 DeepSeek）
        chain = _get_router_chain()
        if not chain:
            response = completion(**params)
            _log_usage(response, self.model)
        else:
            response = self._completion_with_fallback(params, chain)

        # 提取响应内容
        # 某些模型/提供商返回 list（内容块）而非 str，统一转为 str
        content = response.choices[0].message.content
        if isinstance(content, list):
            content = "\n".join(
                item.get("text", str(item)) if isinstance(item, dict) else str(item)
                for item in content
            )
        return content or ""

    def _completion_with_fallback(self, params: Dict[str, Any], chain: List[Dict[str, Any]]):
        """按候选链依次尝试：失败/额度用尽则顺延到下一个，全部失败才抛出最后一个异常。"""
        global _ROUTER_INDEX
        if _ROUTER_INDEX >= len(chain):
            _ROUTER_INDEX = 0

        last_err = None
        start_index = _ROUTER_INDEX
        for idx in range(_ROUTER_INDEX, len(chain)):
            candidate = chain[idx]
            label = candidate.get("label") or candidate["model"]
            call_params = dict(params)
            call_params["model"] = candidate["model"]
            if candidate.get("api_base"):
                call_params["api_base"] = candidate["api_base"]
            else:
                call_params.pop("api_base", None)
            if candidate.get("api_key"):
                call_params["api_key"] = candidate["api_key"]

            try:
                response = completion(**call_params)
                if idx > start_index:
                    print(f"[AI] 已切换模型: {label}")
                _ROUTER_INDEX = idx
                _log_usage(response, label)
                return response
            except Exception as e:
                last_err = e
                _ROUTER_INDEX = idx + 1
                print(f"[AI] 模型调用失败（{label}）: {type(e).__name__}: {str(e)[:200]}")
                if idx + 1 < len(chain):
                    nxt = chain[idx + 1].get("label") or chain[idx + 1]["model"]
                    print(f"[AI] 顺延到下一个模型: {nxt}")

        _ROUTER_INDEX = 0
        raise last_err if last_err is not None else RuntimeError("AI_ROUTER_CHAIN 中没有可用模型")

    def validate_config(self) -> tuple[bool, str]:
        """
        验证配置是否有效

        Returns:
            tuple: (是否有效, 错误信息)
        """
        if not self.model:
            return False, "未配置 AI 模型（model）"

        if not self.api_key:
            return False, "未配置 AI API Key，请在 config.yaml 或环境变量 AI_API_KEY 中设置"

        # 验证模型格式（应该包含 provider/model）
        if "/" not in self.model:
            return False, f"模型格式错误: {self.model}，应为 'provider/model' 格式（如 'deepseek/deepseek-chat'）"

        return True, ""
