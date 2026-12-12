# Modified for this distribution: reduced documentation and English text.
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import ast
import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Optional

import regex
from pydantic import BaseModel

from verl.tools.schemas import OpenAIFunctionToolSchema
from verl.utils.ray_utils import get_event_loop
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

class FunctionCall(BaseModel):
    arguments: str

    name: str

    tool_call_id: Optional[str] = None

class ToolParser(ABC):
    _registry: dict[str, type["ToolParser"]] = {}

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    @property
    def stop_token_ids(self) -> list[int]:

        return []

    @abstractmethod
    async def extract_tool_calls(
        self, responses_ids: list[int], tools: list[OpenAIFunctionToolSchema] = None
    ) -> tuple[str, list[FunctionCall]]:

        raise NotImplementedError

    @classmethod
    def get_tool_parser(cls, name: str, tokenizer):
        if name not in cls._registry:
            raise ValueError(f"Unknown tool parser: {name}")
        return cls._registry[name](tokenizer)

    @classmethod
    def register(cls, name: str):
        def decorator(subclass: type[ToolParser]) -> type[ToolParser]:
            cls._registry[name] = subclass
            return subclass

        return decorator

@ToolParser.register("hermes")
class HermesToolParser(ToolParser):

    def __init__(self, tokenizer) -> None:
        super().__init__(tokenizer)

        self.tool_call_start_token: str = "<tool_call>"
        self.tool_call_end_token: str = "</tool_call>"
        self.tool_call_regex = regex.compile(r"<tool_call>(.*?)</tool_call>", regex.DOTALL)

    @rollout_trace_op
    async def extract_tool_calls(
        self, responses_ids: list[int], tools: list[OpenAIFunctionToolSchema] = None
    ) -> tuple[str, list[FunctionCall]]:
        loop = get_event_loop()
        text = await loop.run_in_executor(None, self.tokenizer.decode, responses_ids)
        if self.tool_call_start_token not in text or self.tool_call_end_token not in text:
            return text, []

        matches = self.tool_call_regex.findall(text)
        function_calls = []
        for match in matches:
            try:
                function_call = json.loads(match)
                name, arguments = function_call["name"], function_call["arguments"]
                function_calls.append(FunctionCall(name=name, arguments=json.dumps(arguments, ensure_ascii=False)))
            except Exception as e:
                logger.error(f"Failed to decode tool call: {e}")

        content = self.tool_call_regex.sub("", text)

        return content, function_calls

@ToolParser.register("gpt-oss")
class GptOssToolParser(ToolParser):

    def __init__(self, tokenizer) -> None:
        super().__init__(tokenizer)

        self.cot_pattern = regex.compile(
            r"<\|start\|>assistant<\|channel\|>analysis<\|message\|>.*?<\|end\|>", regex.DOTALL
        )

        self.partial_cot_pattern = regex.compile(r"<\|channel\|>analysis<\|message\|>(.*?)<\|end\|>", regex.DOTALL)
        self.tool_call_pattern = regex.compile(
            r"<\|start\|>assistant<\|channel\|>[^<]* to=functions\.([^<]+) "
            r"<\|constrain\|>json<\|message\|>(.*?)<\|call\|>",
            regex.DOTALL,
        )

    @rollout_trace_op
    async def extract_tool_calls(
        self, responses_ids: list[int], tools: list[OpenAIFunctionToolSchema] = None
    ) -> tuple[str, list[FunctionCall]]:
        loop = get_event_loop()

        text = await loop.run_in_executor(None, lambda: self.tokenizer.decode(responses_ids, skip_special_tokens=False))

        text = text.replace(self.tokenizer.pad_token, "")

        text = regex.sub(self.cot_pattern, "", text)
        text = regex.sub(self.partial_cot_pattern, "", text)

        matches = regex.findall(self.tool_call_pattern, text)
        if not matches:
            return text, []

        function_calls = []
        for match in matches:
            try:
                name, arguments = match[0], match[1]

                function_calls.append(FunctionCall(name=name, arguments=arguments))
            except Exception as e:
                logger.error(f"Failed to decode tool call: {e}")

        content = regex.sub(self.tool_call_pattern, "", text)

        return content, function_calls

@ToolParser.register("qwen3_coder")
class Qwen3XMLToolParser(ToolParser):

    def __init__(self, tokenizer):
        super().__init__(tokenizer)

        self.tool_call_start_token: str = "<tool_call>"
        self.tool_call_end_token: str = "</tool_call>"
        self.tool_call_prefix: str = "<function="

        self.tool_call_complete_regex = regex.compile(r"<tool_call>(.*?)</tool_call>", regex.DOTALL)
        self.tool_call_regex = regex.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*?)$", regex.DOTALL)
        self.tool_call_function_regex = regex.compile(r"<function=(.*?)</function>|<function=(.*)$", regex.DOTALL)
        self.tool_call_parameter_regex = regex.compile(r"<parameter=(.*?)</parameter>|<parameter=(.*?)$", regex.DOTALL)

    def _parse_xml_function_call(
        self, function_call_str: str, tools: Optional[list[OpenAIFunctionToolSchema]]
    ) -> Optional[FunctionCall]:
        tools = tools or []

        def get_arguments_config(func_name: str) -> dict:
            for config in tools:
                if config.type == "function" and config.function.name == func_name:
                    properties = config.function.parameters.properties
                    return {k: v.model_dump() for k, v in properties.items()}
            logger.warning(f"Tool '{func_name}' is not defined in the tools list.")
            return {}

        def convert_param_value(param_value: str, param_name: str, param_config: dict, func_name: str) -> Any:

            if param_value.lower() == "null":
                return None

            if param_name not in param_config:
                if param_config != {}:
                    logger.warning(
                        f"Parsed parameter '{param_name}' is not defined in the tool "
                        f"parameters for tool '{func_name}', directly returning the string value."
                    )
                return param_value

            if isinstance(param_config[param_name], dict) and "type" in param_config[param_name]:
                param_type = str(param_config[param_name]["type"]).strip().lower()
            else:
                param_type = "string"
            if param_type in ["string", "str", "text", "varchar", "char", "enum"]:
                return param_value
            elif (
                param_type.startswith("int")
                or param_type.startswith("uint")
                or param_type.startswith("long")
                or param_type.startswith("short")
                or param_type.startswith("unsigned")
            ):
                try:
                    param_value = int(param_value)
                except Exception:
                    logger.warning(
                        f"Parsed value '{param_value}' of parameter '{param_name}' is not an integer in tool "
                        f"'{func_name}', degenerating to string."
                    )
                return param_value
            elif param_type.startswith("num") or param_type.startswith("float"):
                try:
                    float_param_value = float(param_value)
                    param_value = (
                        float_param_value if float_param_value - int(float_param_value) != 0 else int(float_param_value)
                    )
                except Exception:
                    logger.warning(
                        f"Parsed value '{param_value}' of parameter '{param_name}' is not a float in tool "
                        f"'{func_name}', degenerating to string."
                    )
                return param_value
            elif param_type in ["boolean", "bool", "binary"]:
                param_value = param_value.lower()
                if param_value not in ["true", "false"]:
                    logger.warning(
                        f"Parsed value '{param_value}' of parameter '{param_name}' is not a "
                        f"boolean (`true` of `false`) in tool '{func_name}', degenerating to false."
                    )
                return param_value == "true"
            else:
                if param_type == "object" or param_type.startswith("dict"):
                    try:
                        param_value = json.loads(param_value)
                        return param_value
                    except Exception:
                        logger.warning(
                            f"Parsed value '{param_value}' of parameter '{param_name}' is not a valid "
                            f"JSON object in tool '{func_name}', will try other methods to parse it."
                        )
                try:

                    param_value = ast.literal_eval(param_value)
                except Exception:
                    logger.warning(
                        f"Parsed value '{param_value}' of parameter '{param_name}' cannot be converted "
                        f"via `ast.literal_eval()` in tool '{func_name}', degenerating to string."
                    )
                return param_value

        end_index = function_call_str.find(">")
        if end_index == -1:
            logger.warning(f"Skipping malformed function call without '>' separator: {function_call_str!r}")
            return None

        function_name = function_call_str[:end_index]
        param_config = get_arguments_config(function_name)
        parameters = function_call_str[end_index + 1 :]
        param_dict = {}
        for match in self.tool_call_parameter_regex.findall(parameters):
            match_text = match[0] if match[0] else match[1]
            idx = match_text.find(">")
            if idx == -1:
                logger.warning(
                    f"Skipping malformed parameter without '>' separator in tool call for function "
                    f"'{function_name}': {match_text!r}"
                )
                continue

            param_name = match_text[:idx]
            param_value = str(match_text[idx + 1 :])

            if param_value.startswith("\n"):
                param_value = param_value[1:]
            if param_value.endswith("\n"):
                param_value = param_value[:-1]

            param_dict[param_name] = convert_param_value(param_value, param_name, param_config, function_name)
        return FunctionCall(name=function_name, arguments=json.dumps(param_dict, ensure_ascii=False))

    def _get_function_calls(self, model_output: str) -> list[str]:

        matched_ranges = self.tool_call_regex.findall(model_output)
        raw_tool_calls = [match[0] if match[0] else match[1] for match in matched_ranges]

        if len(raw_tool_calls) == 0:
            raw_tool_calls = [model_output]

        raw_function_calls = []
        for tool_call in raw_tool_calls:
            raw_function_calls.extend(self.tool_call_function_regex.findall(tool_call))

        function_calls = [match[0] if match[0] else match[1] for match in raw_function_calls]
        return function_calls

    @rollout_trace_op
    async def extract_tool_calls(
        self, responses_ids: list[int], tools: list[OpenAIFunctionToolSchema] = None
    ) -> tuple[str, list[FunctionCall]]:
        loop = get_event_loop()
        text = await loop.run_in_executor(None, self.tokenizer.decode, responses_ids)
        if self.tool_call_start_token not in text:
            return text, []

        try:
            function_calls = self._get_function_calls(text)
            if len(function_calls) == 0:
                return text, []

            tool_calls = [
                self._parse_xml_function_call(function_call_str, tools) for function_call_str in function_calls
            ]
            tool_calls = [tool_call for tool_call in tool_calls if tool_call is not None]

            content_index = text.find(self.tool_call_start_token)
            content_index = content_index if content_index >= 0 else text.find(self.tool_call_prefix)
            content = text[:content_index]

            return content, tool_calls
        except Exception as e:
            logger.exception(f"Error in extracting tool call from response: {e}")
            return text, []

@ToolParser.register("glm")
class GLMToolParser(ToolParser):

    def __init__(self, tokenizer) -> None:
        super().__init__(tokenizer)
        self.tool_call_start_token = "<tool_call>"
        self.tool_call_end_token = "</tool_call>"
        self.observation_token = "<|observation|>"
        self.tool_call_regex = regex.compile(r"<tool_call>(.*?)</tool_call>", regex.DOTALL)
        self.arg_pair_regex = regex.compile(
            r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>",
            regex.DOTALL,
        )

    @property
    def stop_token_ids(self) -> list[int]:
        token_id = self.tokenizer.convert_tokens_to_ids(self.observation_token)
        if isinstance(token_id, int) and token_id >= 0:
            return [token_id]
        return []

    @staticmethod
    def _convert_arg_value(raw_value: str) -> Any:
        value = raw_value.strip()
        try:
            return json.loads(value)
        except Exception:
            return value

    def _parse_tool_call(self, tool_call_text: str) -> FunctionCall:
        first_arg_index = tool_call_text.find("<arg_key>")
        if first_arg_index < 0:
            name = tool_call_text.strip()
            arguments: dict[str, Any] = {}
        else:
            name = tool_call_text[:first_arg_index].strip()
            arguments = {
                key.strip(): self._convert_arg_value(value)
                for key, value in self.arg_pair_regex.findall(tool_call_text[first_arg_index:])
            }
        return FunctionCall(name=name, arguments=json.dumps(arguments, ensure_ascii=False))

    @staticmethod
    def _strip_thinking_markers(content: str) -> str:
        content = regex.sub(r"^\s*<think>.*?</think>", "", content, flags=regex.DOTALL)
        content = regex.sub(r"^\s*</think>", "", content)
        return content

    @rollout_trace_op
    async def extract_tool_calls(
        self, responses_ids: list[int], tools: list[OpenAIFunctionToolSchema] = None
    ) -> tuple[str, list[FunctionCall]]:
        del tools
        loop = get_event_loop()
        text = await loop.run_in_executor(
            None,
            lambda: self.tokenizer.decode(responses_ids, skip_special_tokens=False),
        )
        if self.tool_call_start_token not in text or self.tool_call_end_token not in text:
            return text, []

        matches = self.tool_call_regex.findall(text)
        function_calls: list[FunctionCall] = []
        for match in matches:
            try:
                function_calls.append(self._parse_tool_call(match))
            except Exception as e:
                logger.error(f"Failed to decode GLM tool call: {e}")

        content_index = text.find(self.tool_call_start_token)
        content = self._strip_thinking_markers(text[:content_index])
        return content, function_calls

@ToolParser.register("seed")
class SeedToolParser(ToolParser):

    def __init__(self, tokenizer) -> None:
        super().__init__(tokenizer)
        self.tool_call_start_token = "<seed:tool_call>"
        self.tool_call_end_token = "</seed:tool_call>"
        self.tool_call_regex = regex.compile(r"<seed:tool_call>(.*?)</seed:tool_call>", regex.DOTALL)
        self.function_regex = regex.compile(r"<function=([^>\n]+)>\s*(.*?)</function>", regex.DOTALL)
        self.parameter_regex = regex.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", regex.DOTALL)

    @staticmethod
    def _convert_parameter_value(raw_value: str) -> Any:
        value = raw_value.strip()
        try:
            return json.loads(value)
        except Exception:
            return value

    def _parse_tool_call(self, tool_call_text: str) -> FunctionCall | None:
        match = self.function_regex.search(tool_call_text)
        if not match:
            return None

        name = match.group(1).strip()
        body = match.group(2)
        arguments = {
            key.strip(): self._convert_parameter_value(value) for key, value in self.parameter_regex.findall(body)
        }
        return FunctionCall(name=name, arguments=json.dumps(arguments, ensure_ascii=False))

    @rollout_trace_op
    async def extract_tool_calls(
        self, responses_ids: list[int], tools: list[OpenAIFunctionToolSchema] = None
    ) -> tuple[str, list[FunctionCall]]:
        del tools
        loop = get_event_loop()
        text = await loop.run_in_executor(
            None,
            lambda: self.tokenizer.decode(responses_ids, skip_special_tokens=False),
        )
        if self.tool_call_start_token not in text or self.tool_call_end_token not in text:
            return text, []

        function_calls: list[FunctionCall] = []
        for match in self.tool_call_regex.findall(text):
            try:
                function_call = self._parse_tool_call(match)
                if function_call is not None:
                    function_calls.append(function_call)
            except Exception as e:
                logger.error(f"Failed to decode Seed tool call: {e}")

        content_index = text.find(self.tool_call_start_token)
        return text[:content_index], function_calls

@ToolParser.register("minimax")
class MiniMaxToolParser(ToolParser):

    def __init__(self, tokenizer) -> None:
        super().__init__(tokenizer)
        self.tool_call_start_token = "<minimax:tool_call>"
        self.tool_call_end_token = "</minimax:tool_call>"
        self.tool_call_regex = regex.compile(r"<minimax:tool_call>(.*?)</minimax:tool_call>", regex.DOTALL)
        self.invoke_regex = regex.compile(r'<invoke name="([^"]+)">\s*(.*?)</invoke>', regex.DOTALL)
        self.parameter_regex = regex.compile(r'<parameter name="([^"]+)">(.*?)</parameter>', regex.DOTALL)

    @staticmethod
    def _convert_parameter_value(raw_value: str) -> Any:
        value = raw_value.strip()
        try:
            return json.loads(value)
        except Exception:
            return value

    def _parse_tool_calls(self, tool_call_text: str) -> list[FunctionCall]:
        function_calls: list[FunctionCall] = []
        for name, body in self.invoke_regex.findall(tool_call_text):
            arguments = {
                key.strip(): self._convert_parameter_value(value) for key, value in self.parameter_regex.findall(body)
            }
            function_calls.append(FunctionCall(name=name.strip(), arguments=json.dumps(arguments, ensure_ascii=False)))
        return function_calls

    @rollout_trace_op
    async def extract_tool_calls(
        self, responses_ids: list[int], tools: list[OpenAIFunctionToolSchema] = None
    ) -> tuple[str, list[FunctionCall]]:
        del tools
        loop = get_event_loop()
        text = await loop.run_in_executor(
            None,
            lambda: self.tokenizer.decode(responses_ids, skip_special_tokens=False),
        )
        if self.tool_call_start_token not in text or self.tool_call_end_token not in text:
            return text, []

        function_calls: list[FunctionCall] = []
        for match in self.tool_call_regex.findall(text):
            try:
                function_calls.extend(self._parse_tool_calls(match))
            except Exception as e:
                logger.error(f"Failed to decode MiniMax tool call: {e}")

        content_index = text.find(self.tool_call_start_token)
        return text[:content_index], function_calls

@ToolParser.register("kimi")
class KimiToolParser(ToolParser):

    def __init__(self, tokenizer) -> None:
        super().__init__(tokenizer)
        self.tool_calls_section_start_token = "<|tool_calls_section_begin|>"
        self.tool_calls_section_end_token = "<|tool_calls_section_end|>"
        self.tool_call_begin_token = "<|tool_call_begin|>"
        self.tool_call_argument_begin_token = "<|tool_call_argument_begin|>"
        self.tool_call_end_token = "<|tool_call_end|>"
        self.im_end_token = "<|im_end|>"
        self.tool_call_regex = regex.compile(
            r"<\|tool_call_begin\|>(.*?)<\|tool_call_argument_begin\|>(.*?)<\|tool_call_end\|>",
            regex.DOTALL,
        )

    @property
    def stop_token_ids(self) -> list[int]:
        token_id = self.tokenizer.convert_tokens_to_ids(self.im_end_token)
        if isinstance(token_id, int) and token_id >= 0:
            return [token_id]
        return []

    @staticmethod
    def _parse_arguments(raw_arguments: str) -> dict[str, Any]:
        try:
            arguments = json.loads(raw_arguments.strip())
        except Exception:
            logger.warning("Kimi tool-call arguments are not valid JSON; returning an empty argument dict.")
            return {}
        return arguments if isinstance(arguments, dict) else {}

    @staticmethod
    def _infer_tool_name(
        raw_name: str, arguments: dict[str, Any], tools: Optional[list[OpenAIFunctionToolSchema]]
    ) -> str:
        if not tools:
            return raw_name

        tool_names = [tool.function.name for tool in tools if tool.type == "function"]
        if raw_name in tool_names:
            return raw_name

        compact_raw_name = raw_name.lower().replace("-", "_")
        substring_matches = [name for name in tool_names if name.lower() in compact_raw_name]
        if len(substring_matches) == 1:
            return substring_matches[0]

        argument_keys = set(arguments)
        schema_matches = []
        for tool in tools:
            if tool.type != "function":
                continue
            required = set(tool.function.parameters.required or [])
            if required and required.issubset(argument_keys):
                schema_matches.append(tool.function.name)
        if len(schema_matches) == 1:
            return schema_matches[0]

        return raw_name

    @rollout_trace_op
    async def extract_tool_calls(
        self, responses_ids: list[int], tools: list[OpenAIFunctionToolSchema] = None
    ) -> tuple[str, list[FunctionCall]]:
        loop = get_event_loop()
        text = await loop.run_in_executor(
            None,
            lambda: self.tokenizer.decode(responses_ids, skip_special_tokens=False),
        )
        if self.tool_calls_section_start_token not in text:
            return text, []

        function_calls: list[FunctionCall] = []
        for raw_name, raw_arguments in self.tool_call_regex.findall(text):
            raw_name = raw_name.strip()
            arguments = self._parse_arguments(raw_arguments)
            name = self._infer_tool_name(raw_name, arguments, tools)
            function_calls.append(
                FunctionCall(name=name, arguments=json.dumps(arguments, ensure_ascii=False), tool_call_id=raw_name)
            )

        content_index = text.find(self.tool_calls_section_start_token)
        content = text[:content_index] if content_index >= 0 else text
        return content, function_calls

@ToolParser.register("deepseek_v4")
class DeepSeekV4ToolParser(ToolParser):

    def __init__(self, tokenizer) -> None:
        super().__init__(tokenizer)
        self.dsml_token = "｜DSML｜"
        self.eos_token = "<｜end▁of▁sentence｜>"
        self.think_end_token = "</think>"
        self.tool_calls_start_token = f"<{self.dsml_token}tool_calls>"
        self.tool_calls_end_token = f"</{self.dsml_token}tool_calls>"

        dsml = regex.escape(self.dsml_token)
        self.tool_calls_regex = regex.compile(rf"<{dsml}tool_calls>(.*?)</{dsml}tool_calls>", regex.DOTALL)
        self.invoke_regex = regex.compile(rf'<{dsml}invoke name="(.*?)">(.*?)</{dsml}invoke>', regex.DOTALL)
        self.parameter_regex = regex.compile(
            rf'<{dsml}parameter name="(.*?)" string="(true|false)">(.*?)</{dsml}parameter>',
            regex.DOTALL,
        )

    def _parse_tool_calls(self, tool_calls_text: str) -> list[FunctionCall]:
        function_calls: list[FunctionCall] = []
        for name, body in self.invoke_regex.findall(tool_calls_text):
            arguments: dict[str, Any] = {}
            for param_name, is_string, value in self.parameter_regex.findall(body):
                if is_string == "true":
                    arguments[param_name] = value
                    continue
                try:
                    arguments[param_name] = json.loads(value)
                except Exception:
                    logger.warning(
                        f"DeepSeek-V4 parameter '{param_name}' of tool '{name}' is marked as non-string but "
                        f"is not valid JSON, keeping the raw value."
                    )
                    arguments[param_name] = value
            function_calls.append(FunctionCall(name=name, arguments=json.dumps(arguments, ensure_ascii=False)))
        return function_calls

    @rollout_trace_op
    async def extract_tool_calls(
        self, responses_ids: list[int], tools: list[OpenAIFunctionToolSchema] = None
    ) -> tuple[str, list[FunctionCall]]:
        del tools
        loop = get_event_loop()

        text = await loop.run_in_executor(None, lambda: self.tokenizer.decode(responses_ids, skip_special_tokens=False))
        for token in (self.tokenizer.pad_token, self.eos_token):
            if token:
                text = text.replace(token, "")

        if self.tool_calls_start_token not in text:
            return self._strip_reasoning(text), []

        function_calls: list[FunctionCall] = []
        for match in self.tool_calls_regex.findall(text):
            try:
                function_calls.extend(self._parse_tool_calls(match))
            except Exception as e:
                logger.error(f"Failed to decode DeepSeek-V4 tool call: {e}")

        content = self._strip_reasoning(text[: text.index(self.tool_calls_start_token)])
        return content.removesuffix("\n\n"), function_calls

    def _strip_reasoning(self, text: str) -> str:

        _, _, content = text.rpartition(self.think_end_token)
        return content

@ToolParser.register("gemma4")
class Gemma4ToolParser(ToolParser):

    def __init__(self, tokenizer) -> None:
        super().__init__(tokenizer)
        self.tool_call_start_token = "<|tool_call>"
        self.tool_call_end_token = "<tool_call|>"
        self._stop_token_id = tokenizer.convert_tokens_to_ids("<tool_call|>")
        self.tool_call_regex = regex.compile(r"<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>", regex.DOTALL)
        self.arg_regex = regex.compile(r'(\w+):(?:<\|"\|>(.*?)<\|"\|>|([^,}]*))')

    @property
    def stop_token_ids(self) -> list[int]:

        return [self._stop_token_id]

    def _parse_arguments(self, args_str: str) -> dict:
        result = {}
        for match in self.arg_regex.finditer(args_str):
            key = match.group(1)
            str_val, bare_val = match.group(2), match.group(3)
            if str_val is not None:
                result[key] = str_val
            elif bare_val is not None:
                bare_val = bare_val.strip()
                if bare_val.lower() == "true":
                    result[key] = True
                elif bare_val.lower() == "false":
                    result[key] = False
                elif bare_val.lower() == "null":
                    result[key] = None
                else:
                    try:
                        result[key] = int(bare_val)
                    except ValueError:
                        try:
                            result[key] = float(bare_val)
                        except ValueError:
                            result[key] = bare_val
        return result

    @rollout_trace_op
    async def extract_tool_calls(
        self, responses_ids: list[int], tools: list[OpenAIFunctionToolSchema] = None
    ) -> tuple[str, list[FunctionCall]]:
        loop = get_event_loop()
        text = await loop.run_in_executor(None, lambda: self.tokenizer.decode(responses_ids, skip_special_tokens=False))
        if self.tokenizer.pad_token:
            text = text.replace(self.tokenizer.pad_token, "")

        if self.tool_call_start_token not in text:
            return text, []

        matches = self.tool_call_regex.findall(text)
        if not matches:
            return text, []

        function_calls = []
        for name, args_str in matches:
            try:
                arguments = self._parse_arguments(args_str)
                function_calls.append(FunctionCall(name=name, arguments=json.dumps(arguments, ensure_ascii=False)))
            except Exception as e:
                logger.error(f"Failed to parse Gemma4 tool call: {e}")

        content_idx = text.find(self.tool_call_start_token)
        content = text[:content_idx] if content_idx >= 0 else text
        return content, function_calls
