"""阿里云通义千问 LLM 实现，基于 CrewAI BaseLLM，适配本项目配置与日志规范。"""

from __future__ import annotations

import json
from typing import Any

import requests
from crewai import BaseLLM

from app.core.config import get_settings
from app.observability.logging import get_logger

logger = get_logger(__name__)


class AliyunLLM(BaseLLM):
    """阿里云通义千问 LLM，兼容 CrewAI BaseLLM 接口。"""

    ENDPOINTS = {
        "cn": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        "intl": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
        "finance": "https://dashscope-finance.aliyuncs.com/compatible-mode/v1/chat/completions",
    }

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        region: str | None = None,
        temperature: float | None = None,
        timeout: int | None = None,
    ) -> None:
        """
        初始化阿里云 LLM。未传参数时从 APP_* 配置读取。

        Args:
            model: 模型名称，如 qwen-plus、qwen-turbo
            api_key: API Key，不传则用 APP_LLM_API_KEY
            region: 地域 cn / intl / finance，不传则用 APP_LLM_REGION
            temperature: 采样温度
            timeout: 请求超时秒数
        """
        settings = get_settings()
        model = model or settings.llm_model
        super().__init__(model=model, temperature=temperature)

        self.api_key = api_key or settings.llm_api_key
        if not self.api_key:
            raise ValueError(
                "阿里云 API Key 未配置。请设置环境变量 APP_LLM_API_KEY 或在构造时传入 api_key"
            )

        region = region or settings.llm_region
        if region not in self.ENDPOINTS:
            raise ValueError(
                f"不支持的地域: {region}，支持: {list(self.ENDPOINTS.keys())}"
            )
        self.endpoint = self.ENDPOINTS[region]
        self.region = region
        self.timeout = timeout if timeout is not None else settings.llm_timeout

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        max_iterations: int = 10,
        _retry_on_empty: bool = True,
        **kwargs: Any,
    ) -> str | Any:
        """调用阿里云 Chat Completions API，支持 Function Calling 与多模态消息。"""
        if max_iterations <= 0:
            raise RuntimeError("Function calling 达到最大迭代次数，可能存在无限循环")

        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        self._validate_messages(messages)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.stop and self.supports_stop_words():
            stop_value = self._prepare_stop_words(self.stop)
            if stop_value:
                payload["stop"] = stop_value
        if tools and self.supports_function_calling():
            payload["tools"] = tools

        if callbacks:
            for cb in callbacks:
                if hasattr(cb, "on_llm_start"):
                    try:
                        cb.on_llm_start(messages)
                    except Exception:
                        pass

        logger.info(
            "llm_request",
            endpoint=self.endpoint,
            model=self.model,
            region=self.region,
            num_messages=len(messages),
            raw_messages=messages,
        )

        try:
            response = requests.post(
                self.endpoint,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            result = response.json()
            logger.info("llm_response", result=result)
        except requests.Timeout:
            logger.warning("llm_timeout", timeout=self.timeout)
            raise TimeoutError(f"LLM 请求超时（{self.timeout} 秒）")
        except requests.RequestException as e:
            logger.exception("llm_request_failed", error=str(e))
            raise RuntimeError(f"LLM 请求失败: {e}") from e

        if callbacks:
            for cb in callbacks:
                if hasattr(cb, "on_llm_end"):
                    try:
                        cb.on_llm_end(result)
                    except Exception:
                        pass

        if "choices" not in result or not result["choices"]:
            raise ValueError("响应中未找到 choices 字段")

        message = result["choices"][0].get("message", {})
        # 模型按 function call 返回时：content 常为空字符串，真实内容在 tool_calls 里，走 _handle_function_calls 处理
        if "tool_calls" in message:
            if available_functions:
                return self._handle_function_calls(
                    message["tool_calls"],
                    messages,
                    tools,
                    available_functions,
                    max_iterations - 1,
                )
            raise ValueError(
                "响应包含 tool_calls 但未提供 available_functions，无法执行工具调用"
            )

        content = message.get("content")
        if content is None:
            raise ValueError("响应中未找到 content 字段")

        # 仅当无 tool_calls 且 content 为空时才重试/报错（有 tool_calls 时已在上方处理）
        if isinstance(content, str) and not content.strip():
            if _retry_on_empty:
                logger.warning("llm_empty_content_retry", model=self.model)
                return self.call(
                    messages,
                    tools=tools,
                    callbacks=callbacks,
                    available_functions=available_functions,
                    max_iterations=max_iterations,
                    _retry_on_empty=False,
                    **kwargs,
                )
            raise ValueError(
                "LLM 返回空内容，可能是模型限流或偶发异常，请稍后重试或检查 API 配额"
            )
        return content

    def _handle_function_calls(
        self,
        tool_calls: list[dict],
        messages: list[dict[str, Any]],
        tools: list[dict] | None,
        available_functions: dict[str, Any],
        max_iterations: int,
    ) -> str | Any:
        """处理 Function Calling 递归调用。"""
        if max_iterations <= 0:
            raise RuntimeError("Function calling 达到最大迭代次数，可能存在无限循环")

        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": tool_calls,
        })

        for tool_call in tool_calls:
            fn_info = tool_call.get("function", {})
            fn_name = fn_info.get("name")
            tool_call_id = tool_call.get("id")
            if not tool_call_id:
                raise ValueError(f"tool_call 缺少 id: {tool_call}")

            if fn_name in available_functions:
                try:
                    raw = fn_info.get("arguments", "{}")
                    args = json.loads(raw) if isinstance(raw, str) and raw.strip() else {}
                except json.JSONDecodeError as e:
                    raise ValueError(f"无法解析函数参数: {e}") from e
                try:
                    function_result = available_functions[fn_name](**args)
                except Exception as e:
                    function_result = f"函数执行错误: {str(e)}"
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": str(function_result),
                })
            else:
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": f"函数 {fn_name} 不可用",
                })

        return self.call(messages, tools, None, available_functions, max_iterations - 1)

    def supports_function_calling(self) -> bool:
        # 返回 False，让 CrewAI 走 ReAct 文本解析路径（Action: / Action Input:），
        # 由 CrewAgentExecutor._invoke_loop_react() 解析输出并执行工具。
        # 阿里云模型常把“要调用工具”写在 content 里而非返回 tool_calls，故不用 API 的 function calling。
        return False

    def supports_stop_words(self) -> bool:
        return True

    def _validate_messages(self, messages: list[dict[str, Any]]) -> None:
        """校验消息格式（含多模态 content）。"""
        valid_roles = {"system", "user", "assistant", "tool"}
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                raise ValueError(f"消息 {i} 必须是字典: {msg}")
            if "role" not in msg or msg["role"] not in valid_roles:
                raise ValueError(f"消息 {i} 缺少或无效的 role: {msg}")
            if msg["role"] == "tool":
                if "tool_call_id" not in msg or "content" not in msg:
                    raise ValueError(f"tool 消息 {i} 缺少 tool_call_id/content: {msg}")
            elif "content" not in msg and msg.get("tool_calls") is None:
                raise ValueError(f"消息 {i} 缺少 content 且无 tool_calls: {msg}")
            else:
                content = msg.get("content")
                if content is not None and not isinstance(content, (str, list)):
                    raise ValueError(f"消息 {i} 的 content 须为 str 或 list: {type(content)}")
                if isinstance(content, list):
                    for j, item in enumerate(content):
                        if not isinstance(item, dict) or "type" not in item:
                            raise ValueError(f"消息 {i} content[{j}] 须为含 type 的 dict: {item}")

    def _prepare_stop_words(
        self, stop: str | list[str | int]
    ) -> str | list[str | int] | None:
        """准备 stop 参数。"""
        if not stop:
            return None
        if isinstance(stop, str):
            return stop
        if isinstance(stop, list) and stop:
            return stop
        return None

    def get_context_window_size(self) -> int:
        """根据模型名返回上下文窗口大小（Token 数）。"""
        m = self.model.lower()
        if "long" in m:
            return 200_000
        if "max" in m or "plus" in m or "turbo" in m or "flash" in m:
            return 8192
        return 8192
