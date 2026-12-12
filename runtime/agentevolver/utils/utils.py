from typing import Any, List, Dict, Union
import torch
from loguru import logger
import json
import re

def convert_tool_to_user_message(tool_message, format="qwen"):
    assert format == "qwen"

    if tool_message["role"] == "user":
        return tool_message
    elif tool_message["role"] == "tool" and len(tool_message["tool_calls"])>0:
        assert len(tool_message["tool_calls"])==1
        return {
            "role": "user",
            "content": str(tool_message["tool_calls"][0]['result'])
        }

def _trim_to_safe_utf8_boundary(tokens, tokenizer):

    MAX_TRIM = 4
    for trim in range(MAX_TRIM + 1):
        candidate = tokens if trim == 0 else tokens[:-trim]
        if len(candidate) == 0:
            break
        last_token_str = tokenizer.convert_ids_to_tokens([candidate[-1].item()])[0]

        if not (last_token_str.startswith("<0x") and last_token_str.endswith(">")):
            return candidate
    return tokens[:-MAX_TRIM] if len(tokens) > MAX_TRIM else tokens[:1]

def clip_state_content_correctly(tokenizer, state_content: str, max_env_len: int) -> str:

    tokens = tokenizer(state_content, return_tensors="pt", padding=False)["input_ids"][0]

    if len(tokens) <= max_env_len:
        return state_content

    truncated_tokens = _trim_to_safe_utf8_boundary(tokens[:max_env_len], tokenizer)

    if hasattr(tokenizer, 'decode'):
        try:
            truncated_content = tokenizer.decode(truncated_tokens, skip_special_tokens=False)
            return truncated_content
        except:
            try:
                truncated_content = tokenizer.decode(truncated_tokens, skip_special_tokens=True)
                return truncated_content
            except:
                pass

    for i in range(min(10, max_env_len)):
        try:
            test_tokens = tokens[:max_env_len - i]
            truncated_content = tokenizer.decode(test_tokens, skip_special_tokens=False)
            logger.warning(f"Had to reduce token count by {i} to successfully decode")
            return truncated_content
        except:
            continue

    logger.error("All token-based truncation methods failed, falling back to character truncation")
    return state_content[:max_env_len]

def get_batched_exponential_decay_weights_vectorized(
    lens: list[int],
    start_val: float = 10.0,
    end_val: float = 1.0,
    decay_reach_percent: float = 0.85,
    padding_value: float = 0.0,
    device: str | torch.device | None = None,
) -> torch.Tensor:

    if not lens:
        return torch.empty(0, 0, device=device)

    batch_size = len(lens)
    max_len = max(lens)
    lens_tensor = torch.tensor(lens, dtype=torch.float32, device=device)

    amplitude = start_val - end_val

    decay_end_index = (lens_tensor - 1).clamp(min=1) * decay_reach_percent

    decay_rate = -torch.log(torch.tensor(0.01, device=device)) / decay_end_index

    indices = torch.arange(max_len, device=device)

    exponent = -decay_rate.unsqueeze(1) * indices

    calculated_weights = amplitude * torch.exp(exponent) + end_val

    mask = indices < lens_tensor.unsqueeze(1)

    final_weights = torch.where(mask, calculated_weights, torch.tensor(padding_value, device=device))

    return final_weights

def extract_json_from_str(content: str) -> Union[Dict, List, Any]:

    if not content:
        return {}

    content = content.strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    pattern = r"```json\s*([\s\S]*?)\s*```"
    match = re.search(pattern, content)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    pattern = r"```\s*([\s\S]*?)\s*```"
    match = re.search(pattern, content)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    try:
        start_brace = content.find('{')
        start_bracket = content.find('[')

        start = -1
        end = -1

        if start_brace != -1 and (start_bracket == -1 or start_brace < start_bracket):
            start = start_brace
            end = content.rfind('}')
        elif start_bracket != -1:
            start = start_bracket
            end = content.rfind(']')

        if start != -1 and end != -1 and end > start:
            json_str = content[start : end + 1]
            return json.loads(json_str)
    except json.JSONDecodeError:
        pass

    logger.warning(f"Failed to extract JSON from string: {content[:100]}...")
    return {}

def seed_everything(seed: int = 42):

    import random
    import numpy as np
    import os

    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Global seed set to {seed}")