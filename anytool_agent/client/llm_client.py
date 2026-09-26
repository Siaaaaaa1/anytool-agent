"""
anytool_agent/client/llm_client.py
DashScope/OpenAI-compatible LLM client with rate limiting and model rotation.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from abc import ABC, abstractmethod
import json
import os
import time
import threading
from collections import deque
from typing import Any, Optional, Protocol, Iterator, Generator, cast, Sequence, Union

def clean_invalid_chars(text: str) -> str:

    if not text:
        return text
    return ''.join(
        char if ord(char) >= 32 or char in '\n\r\t' else '?'
        for char in text
    )

from loguru import logger
import requests
import urllib3

# When set, inline the model's separate `reasoning_content` field (Qwen3/DashScope
# thinking output) into the returned content as <think>...</think>. Default OFF so
# all existing callers (RL rollout, task generation, graders) are byte-for-byte
# unchanged; only the think-distillation path opts in via DASHSCOPE_INLINE_REASONING=1.
os.environ.setdefault("DASHSCOPE_INLINE_REASONING", "1")
_INLINE_REASONING = os.environ.get("DASHSCOPE_INLINE_REASONING", "0").strip() in ("1", "true", "yes")
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class RateLimiter:

    def __init__(self, max_requests_per_minute: int = 200,
                 max_concurrent_requests: int = 30):
        self.max_requests_per_minute = max_requests_per_minute
        self._requests_in_window: deque = deque()
        self._concurrent_lock = threading.Semaphore(max_concurrent_requests)
        self._condition = threading.Condition(threading.RLock())

        self._backoff_lock = threading.Lock()
        self._backoff_until: float = 0.0
        self._consecutive_429s: int = 0

    def notify_rate_limited(self):

        with self._backoff_lock:
            self._consecutive_429s += 1
            wait = min(5.0 * (2 ** min(self._consecutive_429s - 1, 2)), 30.0)
            new_until = time.time() + wait
            if new_until > self._backoff_until:
                self._backoff_until = new_until
            logger.warning(
                f"[RateLimiter] 429 #{self._consecutive_429s}, "
                f"Global backoff {wait:.0f}s"
            )
        with self._condition:
            self._condition.notify_all()

    def notify_success(self):

        with self._backoff_lock:
            if self._consecutive_429s > 0:
                self._consecutive_429s = max(0, self._consecutive_429s - 1)

    def acquire(self):

        self._concurrent_lock.acquire()
        with self._condition:
            while True:
                with self._backoff_lock:
                    remaining = self._backoff_until - time.time()
                if remaining > 0:
                    self._condition.wait(timeout=min(remaining, 2.0))
                    continue

                now = time.time()
                while (self._requests_in_window
                       and now - self._requests_in_window[0] >= 60):
                    self._requests_in_window.popleft()

                if len(self._requests_in_window) < self.max_requests_per_minute:
                    self._requests_in_window.append(now)
                    return

                wait_time = 60.0 - (now - self._requests_in_window[0])
                if wait_time > 0:
                    self._condition.wait(timeout=wait_time)

    def release(self):

        with self._condition:
            self._condition.notify_all()
        self._concurrent_lock.release()


_session = None
_session_lock = threading.Lock()


def get_session() -> requests.Session:
    global _session
    if _session is None:
        with _session_lock:
            if _session is None:  # double-checked locking
                s = requests.Session()
                retry_strategy = Retry(
                    total=1,
                    backoff_factor=1,
                    status_forcelist=[500, 502, 503, 504],
                )
                adapter = HTTPAdapter(
                    pool_connections=100,
                    pool_maxsize=200,
                    max_retries=retry_strategy,
                )
                s.mount("http://", adapter)
                s.mount("https://", adapter)
                _session = s
    return _session


try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


class LlmRateLimitException(Exception):




    def __init__(self, model: str, consecutive: int):
        self.model = model
        self.consecutive = consecutive
        super().__init__(f"model={model!r} hit 429 {consecutive} consecutive times → switch to next model")


class LlmException(Exception):
    def __init__(self, typ: str):
        self._type = typ

    @property
    def typ(self):
        return self._type


_rate_limiter_registry: dict[tuple, RateLimiter] = {}
_rate_limiter_registry_lock = threading.Lock()

_PER_MODEL_429: dict[str, int] = {}
_PER_MODEL_429_LOCK = threading.Lock()
_MODEL_429_SWITCH_THRESH = int(os.environ.get("MODEL_429_SWITCH_THRESH", "3"))
_LLM_HTTP_MAX_RETRIES = int(os.environ.get("DASHSCOPE_LLM_HTTP_BURST_RETRIES", "5"))


def _record_model_429(model: str) -> int:

    with _PER_MODEL_429_LOCK:
        _PER_MODEL_429[model] = _PER_MODEL_429.get(model, 0) + 1
        return _PER_MODEL_429[model]


def _clear_model_429(model: str) -> None:
    with _PER_MODEL_429_LOCK:
        _PER_MODEL_429[model] = 0


def _get_shared_rate_limiter(max_rpm: int, max_conc: int,
                              model_name: str = "") -> RateLimiter:

    key = (model_name, max_rpm, max_conc)
    with _rate_limiter_registry_lock:
        if key not in _rate_limiter_registry:
            _rate_limiter_registry[key] = RateLimiter(
                max_requests_per_minute=max_rpm,
                max_concurrent_requests=max_conc,
            )
        return _rate_limiter_registry[key]


def _normalize_model_pool(
    model_names: Optional[Union[Sequence[str], Any]],
    primary: str,
) -> list[str]:

    primary = (primary or "qwen3.7-max").strip()
    if not model_names:
        return [primary]
    seen: set[str] = set()
    out: list[str] = []
    for x in list(model_names):
        s = str(x).strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    if primary not in out:
        return [primary, *out]
    out.remove(primary)
    return [primary, *out]


def _resolve_int(opt: Optional[int], env_key: str, default: int) -> int:
    if opt is not None:
        return int(opt)
    ev = os.getenv(env_key)
    if ev is not None and ev.strip() != "":
        return int(ev.strip())
    return default


class DashScopeClient:





    def __init__(self, api_key: Optional[str] = None,
                 model_name: str = "qwen3.7-max",
                 temperature: float = 0.7,
                 max_tokens: int = 2048,
                 model_names: Optional[Union[Sequence[str], Any]] = None,
                 max_requests_per_minute: Optional[int] = None,
                 max_concurrent_requests: Optional[int] = None):

        if load_dotenv:
            load_dotenv()

        self.api_key = (api_key
                        or os.getenv("DASHSCOPE_API_KEY")
                        or os.getenv("OPENAI_API_KEY")
                        or "dummy_key")

        self.temperature = temperature
        self.max_tokens = max_tokens

        self.base_url = (
            os.getenv("DASHSCOPE_BASE_URL")
            or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )

        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        pool = _normalize_model_pool(model_names, model_name)
        if len(pool) <= 1:
            self._model_names: list[str] = []
            self.model_name = pool[0] if pool else model_name
        else:
            self._model_names = pool
            self.model_name = model_name

        self._model_rr_lock = threading.Lock()
        self._model_rr_index = 0

        rpm = _resolve_int(
            max_requests_per_minute, "DASHSCOPE_MAX_RPM", 200)
        conc = _resolve_int(
            max_concurrent_requests, "DASHSCOPE_MAX_CONCURRENT", 30)
        _rl_model_key = self.model_name if not self._model_names else ""
        self._rate_limiter = _get_shared_rate_limiter(rpm, conc, model_name=_rl_model_key)
        self._dashscope_rpm = rpm
        self._dashscope_conc = conc

        if self._model_names:
            logger.info(
                f"[DashScopeClient] model round-robin ({len(self._model_names)}): "
                f"{self._model_names[:6]}{'...' if len(self._model_names) > 6 else ''} | "
                f"limits rpm={rpm} concurrent={conc}"
            )
        else:
            logger.info(
                f"[DashScopeClient] model={self.model_name} | "
                f"limits rpm={rpm} concurrent={conc}"
            )

    def set_model(self, model_name: str):

        self.model_name = model_name
        self._model_names = []
        with self._model_rr_lock:
            self._model_rr_index = 0

    def _pick_model_for_request(self) -> str:
        if not self._model_names:
            return self.model_name
        with self._model_rr_lock:
            i = self._model_rr_index % len(self._model_names)
            self._model_rr_index += 1
            return self._model_names[i]

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #

    def chat(self, messages: list[dict[str, str]],
             sampling_params: dict[str, Any] = None,
             **kwargs) -> str:

        params = sampling_params.copy() if sampling_params else {}
        params.update(kwargs)
        result = self.chat_completion(messages, stream=False, **params)
        return result if isinstance(result, str) else ""

    def chat_stream(self, messages: list[dict[str, str]],
                    sampling_params: dict[str, Any]) -> Generator[str, None, None]:

        return self.chat_stream_with_retry(messages, **sampling_params)

    def chat_completion(self, messages: list[dict[str, str]],
                        stream: bool = False,
                        **kwargs) -> "str | Generator[str, None, None]":





        url = f"{self.base_url.rstrip('/')}/chat/completions"

        req_kwargs = dict(kwargs)
        if "model" in req_kwargs and req_kwargs["model"]:
            chosen_model = req_kwargs.pop("model")
        else:
            chosen_model = self._pick_model_for_request()

        params = {
            "model": chosen_model,
            "messages": messages,
            "stream": stream,
            **req_kwargs,
        }

        if "temperature" not in params and self.temperature is not None:
            params["temperature"] = self.temperature
        if "max_tokens" not in params and self.max_tokens is not None:
            params["max_tokens"] = self.max_tokens

        _model_name = str(params.get("model", ""))
        _QWEN_MAX_LIMIT = {
            "qwen-max": 8192,
            "qwen3-32b": 16384,
        }
        for _pat, _lim in _QWEN_MAX_LIMIT.items():
            if _pat in _model_name and params.get("max_tokens", 0) > _lim:
                params["max_tokens"] = _lim
                break

        if not stream and "enable_thinking" not in params and "qwen3" in _model_name.lower():
            params["enable_thinking"] = False

        if stream:
            return self._handle_stream_response_with_rate_limit(url, params)

        try:
            return self._handle_normal_response_with_rate_limit(url, params)
        except LlmRateLimitException:
            raise
        except LlmException:
            raise
        except requests.exceptions.ConnectionError as e:
            logger.error(f"API connection failed: {e}")
            return ""
        except requests.exceptions.Timeout as e:
            logger.error(f"API timeout: {e}")
            return ""
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            return ""
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse API response: {e}")
            return ""
        except Exception as e:
            logger.error(f"Unexpected error in chat_completion: {e}")
            return ""

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _extract_error_message(response: requests.Response) -> str:

        try:
            error_json = response.json()
            error_data = error_json.get('error', {})
            if isinstance(error_data, dict):
                return error_data.get('message', '')
            return str(error_data)
        except (json.JSONDecodeError, Exception):
            return clean_invalid_chars(response.text)

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #

    def _handle_normal_response_with_rate_limit(self, url: str,
                                                 params: dict) -> str:






        max_attempts = _LLM_HTTP_MAX_RETRIES

        for attempt in range(max_attempts):
            self._rate_limiter.acquire()
            acquired = True
            response = None

            try:
                response = get_session().post(
                    url,
                    headers=self.headers,
                    json=params,
                    timeout=300,
                    proxies={"http": None, "https": None},
                    verify=False,
                )

                if not response.ok:
                    message = self._extract_error_message(response)

                    if response.status_code == 429 or "limit" in message.lower():
                        _called_model = str(params.get("model", self.model_name))
                        consecutive = _record_model_429(_called_model)
                        logger.info(
                            f"[normal] Rate limit #{consecutive} for model={_called_model!r} "
                            f"(attempt {attempt+1}/{max_attempts}), msg={message[:80]}"
                        )
                        response.close()
                        response = None
                        self._rate_limiter.release()
                        acquired = False
                        _model_limiter = _get_shared_rate_limiter(
                            self._dashscope_rpm, self._dashscope_conc,
                            model_name=_called_model)
                        _model_limiter.notify_rate_limited()
                        if consecutive >= _MODEL_429_SWITCH_THRESH:
                            _clear_model_429(_called_model)
                            raise LlmRateLimitException(_called_model, consecutive)
                        continue

                    elif "inappropriate content" in message:
                        raise LlmException("inappropriate content")

                    elif response.status_code == 404:
                        model_name = params.get("model", "unknown")
                        raise LlmException(f"model_not_found:{model_name}:{message[:100]}")

                    else:
                        logger.error(
                            f"[normal] API error {response.status_code}: "
                            f"{message[:200]}"
                        )
                        return ""

                response_text = clean_invalid_chars(response.text)
                try:
                    result = json.loads(response_text)
                except json.JSONDecodeError as e:
                    logger.error(
                        f"[normal] JSON parse error: {e}, "
                        f"text={response_text[:200]}"
                    )
                    return ""

                choices = result.get("choices", [])
                if choices:
                    msg = choices[0]["message"]
                    content = msg.get("content")
                    if _INLINE_REASONING:
                        reasoning = msg.get("reasoning_content")
                        if reasoning and str(reasoning).strip():
                            content = (
                                f"<think>\n{str(reasoning).strip()}\n</think>\n"
                                + (str(content).strip() if content else "")
                            )
                    self._rate_limiter.notify_success()
                    return content.strip() if content else ""
                else:
                    logger.error(f"[normal] Unexpected response format: {result}")
                    return ""

            except LlmRateLimitException:
                raise

            except LlmException:
                raise

            except requests.exceptions.Timeout:
                logger.warning(f"[normal] Timeout on attempt {attempt+1}/{max_attempts}, retrying")
                continue

            except requests.exceptions.ConnectionError as e:
                logger.warning(
                    f"[normal] ConnectionError on attempt {attempt+1}/{max_attempts}: {e}, retrying"
                )
                continue

            except requests.exceptions.ChunkedEncodingError as e:
                logger.warning(
                    f"[normal] ChunkedEncodingError on attempt {attempt+1}/{max_attempts}: {e}, retrying"
                )
                continue

            except requests.exceptions.RequestException as e:
                logger.warning(
                    f"[normal] RequestException on attempt {attempt+1}/{max_attempts}: {e}, retrying"
                )
                continue

            except Exception as e:
                logger.warning(
                    f"[normal] Unexpected error on attempt {attempt+1}/{max_attempts}: {e}, retrying"
                )
                continue

            finally:
                if acquired:
                    self._rate_limiter.release()
                    acquired = False
                if response is not None:
                    try:
                        response.close()
                    except Exception:
                        pass

        logger.error(f"[normal] Failed after {max_attempts} attempts")
        return ""

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #

    def _handle_stream_response_with_rate_limit(
            self, url: str, params: dict) -> Generator[str, None, None]:








        max_attempts = _LLM_HTTP_MAX_RETRIES

        for attempt in range(max_attempts):
            self._rate_limiter.acquire()
            acquired = True
            response = None

            try:
                response = get_session().post(
                    url,
                    headers=self.headers,
                    json=params,
                    stream=True,
                    timeout=300,
                    proxies={"http": None, "https": None},
                    verify=False,
                )

                if not response.ok:
                    message = self._extract_error_message(response)

                    if response.status_code == 429 or "limit" in message.lower():
                        logger.info(
                            f"[stream] Rate limit (attempt {attempt+1}/{max_attempts}), "
                            f"status={response.status_code}"
                        )
                        response.close()
                        response = None
                        self._rate_limiter.release()
                        acquired = False
                        self._rate_limiter.notify_rate_limited()
                        continue

                    elif "inappropriate content" in message:
                        yield "[inappropriate content]"
                        return

                    else:
                        logger.error(
                            f"[stream] API error {response.status_code}: "
                            f"{message[:200]}"
                        )
                        return

                self._rate_limiter.release()
                acquired = False

                _in_reasoning = False
                try:
                    for line in response.iter_lines():
                        if not line:
                            continue
                        line = line.decode('utf-8')
                        if not line.startswith('data: '):
                            continue
                        data = line[6:]
                        if data == '[DONE]':
                            break
                        try:
                            chunk = json.loads(clean_invalid_chars(data))
                            choices = chunk.get("choices", [])
                            if choices:
                                choice = choices[0]
                                delta = choice.get("delta", {})
                                if _INLINE_REASONING:
                                    reasoning = delta.get("reasoning_content")
                                    if reasoning:
                                        if not _in_reasoning:
                                            _in_reasoning = True
                                            yield "Thinking begins\n"
                                        yield reasoning
                                    content = delta.get("content")
                                    if content:
                                        if _in_reasoning:
                                            _in_reasoning = False
                                            yield "\nThinking ends\n"
                                        yield content
                                    continue
                                content = delta.get("content")
                                if content:
                                    yield content
                        except json.JSONDecodeError:
                            continue

                except requests.exceptions.ChunkedEncodingError:
                    logger.error("[stream] ChunkedEncodingError during read")
                except requests.exceptions.ConnectionError:
                    logger.error("[stream] ConnectionError during read")
                except GeneratorExit:
                    logger.debug("[stream] Generator closed by caller")
                    raise
                except Exception as e:
                    logger.error(f"[stream] Read error: {e}")
                finally:
                    if response is not None:
                        try:
                            response.close()
                        except Exception:
                            pass
                        response = None

                return

            except GeneratorExit:
                logger.debug("[stream] GeneratorExit in outer try")
                return

            except LlmException:
                raise

            except Exception as e:
                logger.warning(
                    f"[stream] Connection error on attempt {attempt+1}/{max_attempts}: {e}, retrying"
                )
                continue

            finally:
                if acquired:
                    self._rate_limiter.release()
                    acquired = False
                if response is not None:
                    try:
                        response.close()
                    except Exception:
                        pass

        logger.error(f"[stream] Failed after {max_attempts} attempts")
        return

    # # ------------------------------------------------------------------ #
    # # ------------------------------------------------------------------ #

    # def _handle_normal_response(self, url: str, params: dict) -> str:
    #     """
    #     _handle_normal_response_with_rate_limit。
    #     """
    #     no_proxy = {"http": None, "https": None}

    #     response = None
    #     try:
    #         response = get_session().post(
    #             url,
    #             headers=self.headers,
    #             json=params,
    #             timeout=300,
    #             proxies=no_proxy,
    #             verify=False,
    #         )
    #     except requests.exceptions.ConnectionError as e:
    #         logger.error(f"[normal_no_rl] ConnectionError: {e}")
    #         return ""
    #     except requests.exceptions.Timeout as e:
    #         logger.error(f"[normal_no_rl] Timeout: {e}")
    #         return ""
    #     except requests.exceptions.ChunkedEncodingError as e:
    #         logger.error(f"[normal_no_rl] ChunkedEncodingError: {e}")
    #         return ""
    #     except requests.exceptions.ContentDecodingError as e:
    #         logger.error(f"[normal_no_rl] ContentDecodingError: {e}")
    #         return ""
    #     except requests.exceptions.RequestException as e:
    #         logger.error(f"[normal_no_rl] RequestException: {e}")
    #         return ""

    #     if not response.ok:
    #         message = self._extract_error_message(response)
    #         if "inappropriate content" in message:
    #             raise LlmException("inappropriate content")
    #         if "limit" in message.lower() or response.status_code == 429:
    #             raise LlmException("hit limit")
    #         logger.error(
    #             f"[normal_no_rl] API error {response.status_code}: "
    #             f"{message[:200]}"
    #         )
    #         try:
    #             response.raise_for_status()
    #         except Exception:
    #             pass
    #         return ""

    #     response_text = clean_invalid_chars(response.text)
    #     try:
    #         result = json.loads(response_text)
    #     except json.JSONDecodeError as e:
    #         logger.error(
    #             f"[normal_no_rl] JSON parse error: {e}, "
    #             f"text={response_text[:200]}"
    #         )
    #         return ""

    #     choices = result.get("choices", [])
    #     if choices:
    #         content = choices[0]["message"]["content"]
    #         return content.strip() if content else ""
    #     else:
    #         logger.error(f"[normal_no_rl] Unexpected response format: {result}")
    #         return ""

    # # ------------------------------------------------------------------ #
    # # ------------------------------------------------------------------ #

    # def _handle_stream_response(self, url: str,
    #                              params: dict) -> Generator[str, None, None]:
    #     """
    #     _handle_stream_response_with_rate_limit。
    #     """
    #     no_proxy = {"http": None, "https": None}

    #     response = None
    #     try:
    #         response = get_session().post(
    #             url,
    #             headers=self.headers,
    #             json=params,
    #             stream=True,
    #             timeout=300,
    #             proxies=no_proxy,
    #             verify=False,
    #         )
    #     except requests.exceptions.ConnectionError as e:
    #         logger.error(f"[stream_no_rl] ConnectionError: {e}")
    #         return
    #     except requests.exceptions.Timeout as e:
    #         logger.error(f"[stream_no_rl] Timeout: {e}")
    #         return
    #     except requests.exceptions.ChunkedEncodingError as e:
    #         logger.error(f"[stream_no_rl] ChunkedEncodingError: {e}")
    #         return
    #     except requests.exceptions.ContentDecodingError as e:
    #         logger.error(f"[stream_no_rl] ContentDecodingError: {e}")
    #         return
    #     except requests.exceptions.RequestException as e:
    #         logger.error(f"[stream_no_rl] RequestException: {e}")
    #         return

    #     if not response.ok:
    #         message = self._extract_error_message(response)
    #         if "inappropriate content" in message:
    #             raise LlmException("inappropriate content")
    #         if "limit" in message.lower() or response.status_code == 429:
    #             raise LlmException("hit limit")
    #         logger.error(
    #             f"[stream_no_rl] API error {response.status_code}: "
    #             f"{message[:200]}"
    #         )
    #         try:
    #             response.raise_for_status()
    #         except Exception:
    #             pass
    #         return

    #     try:
    #         for line in response.iter_lines():
    #             if not line:
    #                 continue
    #             line = line.decode('utf-8')
    #             if not line.startswith('data: '):
    #                 continue
    #             data = line[6:]
    #             if data == '[DONE]':
    #                 break
    #             try:
    #                 chunk = json.loads(clean_invalid_chars(data))
    #                 choices = chunk.get("choices", [])
    #                 if choices:
    #                     choice = choices[0]
    #                     delta = choice.get("delta", {})
    #                     content = delta.get("content")
    #                     if content:
    #                         yield content
    #             except json.JSONDecodeError:
    #                 continue

    #     except requests.exceptions.ChunkedEncodingError:
    #         logger.error("[stream_no_rl] Stream interrupted: ChunkedEncodingError")
    #         return
    #     except requests.exceptions.ConnectionError:
    #         logger.error("[stream_no_rl] Stream interrupted: ConnectionError")
    #         return
    #     except GeneratorExit:
    #         logger.debug("[stream_no_rl] Generator closed by caller")
    #         raise
    #     except Exception as e:
    #         logger.error(f"[stream_no_rl] Stream error: {e}")
    #         return
    #     finally:
    #         if response is not None:
    #             try:
    #                 response.close()
    #             except Exception:
    #                pass

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #

    def chat_with_retry(self, messages: list[dict[str, str]],
                        max_retries: int = 10,
                        retry_delay: float = 1.0,
                        **kwargs) -> str:

        for attempt in range(max_retries):
            try:
                result = cast(
                    str,
                    self.chat_completion(messages, stream=False, **kwargs)
                )
                if result:
                    return result
                logger.warning(
                    f"[chat_with_retry] Empty result on attempt {attempt+1}"
                )

            except LlmException as e:
                if e.typ == 'inappropriate content':
                    logger.warning("[chat_with_retry] LLM blocked: inappropriate content")
                    return "[inappropriate content]"
                elif e.typ == 'hit limit':
                    logger.info(
                        f"[chat_with_retry] Rate limit on attempt {attempt+1}"
                    )
                else:
                    logger.warning(
                        f"[chat_with_retry] LlmException on attempt "
                        f"{attempt+1}: {e.typ}"
                    )

            except Exception as e:
                logger.warning(
                    f"[chat_with_retry] Exception on attempt {attempt+1}: {e}"
                )

            if attempt < max_retries - 1:
                wait = min(retry_delay * (2 ** attempt), 60.0)
                logger.info(
                    f"[chat_with_retry] Waiting {wait:.1f}s before "
                    f"attempt {attempt+2}"
                )
                time.sleep(wait)

        logger.error(f"[chat_with_retry] All {max_retries} attempts failed")
        return ""

    def chat_stream_with_retry(self, messages: list[dict[str, str]],
                               max_retries: int = 3,
                               retry_delay: float = 10.0,
                               **kwargs) -> Generator[str, None, None]:

        for attempt in range(max_retries):
            try:
                stream_gen = cast(
                    Generator[str, None, None],
                    self.chat_completion(messages, stream=True, **kwargs)
                )
                first_chunk = next(stream_gen, None)
                if first_chunk is not None:
                    yield first_chunk
                    yield from stream_gen
                    return
                else:
                    logger.warning(
                        f"[stream_with_retry] Empty stream on attempt {attempt+1}"
                    )

            except LlmException as e:
                if e.typ == 'inappropriate content':
                    logger.warning(
                        "[stream_with_retry] LLM blocked: inappropriate content"
                    )
                    yield "[inappropriate content]"
                    return
                logger.warning(
                    f"[stream_with_retry] LlmException on attempt "
                    f"{attempt+1}: {e.typ}"
                )

            except StopIteration:
                logger.warning(
                    f"[stream_with_retry] StopIteration on attempt {attempt+1}"
                )

            except Exception as e:
                logger.warning(
                    f"[stream_with_retry] Exception on attempt {attempt+1}: {e}"
                )

            if attempt < max_retries - 1:
                logger.info(
                    f"[stream_with_retry] Waiting {retry_delay}s before "
                    f"attempt {attempt+2}"
                )
                time.sleep(retry_delay)

        logger.error(f"[stream_with_retry] All {max_retries} attempts failed")
        return


def dashscope_from_task_manager(task_manager_cfg: Any, **kwargs: Any) -> DashScopeClient:





    def _get(key: str, default: Any = None) -> Any:
        if task_manager_cfg is None:
            return default
        if hasattr(task_manager_cfg, "get"):
            return task_manager_cfg.get(key, default)
        return getattr(task_manager_cfg, key, default)

    def _is_missing(v: Any) -> bool:
        if v is None:
            return True
        try:
            from omegaconf import MISSING, OmegaConf  # type: ignore

            if v is MISSING:
                return True
            if OmegaConf.is_config(v) and not OmegaConf.is_interpolation(v):
                if hasattr(v, "__len__") and len(v) == 0:  # type: ignore[arg-type]
                    return True
        except Exception:
            pass
        return False

    primary = _get("llm_client", "qwen3-max") or "qwen3-max"
    pool = _get("llm_model_pool", None)
    if _is_missing(pool):
        pool = None
    rpm = _get("dashscope_max_rpm", None)
    conc = _get("dashscope_max_concurrent", None)
    if _is_missing(rpm):
        rpm = None
    if _is_missing(conc):
        conc = None
    return DashScopeClient(
        model_name=primary,
        model_names=pool,
        max_requests_per_minute=rpm,
        max_concurrent_requests=conc,
        **kwargs,
    )
