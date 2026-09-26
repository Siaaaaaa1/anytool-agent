"""
anytool_agent/utils/compute_madness.py
Repetition and non-ASCII detection utilities.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import re
from functools import cache

WHITE_LIST_REGEX_PARTS = {
    'common_symbols': '‘’“”–—…•™©®°±µ′″℉℃·×',
    'chinese_punct': '，。！？、；：“”‘’（）【】《》（）——……「」『』',
    'emoji': (
        '\U0001F300-\U0001F5FF'
        '\U0001F600-\U0001F64F'
        '\U0001F680-\U0001F6FF'
        '\U0001F700-\U0001F77F'
        '\U0001F780-\U0001F7FF'
        '\U0001F800-\U0001F8FF'
        '\U0001F900-\U0001F9FF'
        '\U0001FA00-\U0001FA6F'
        '\U0001FA70-\U0001FAFF'
        '\u2702-\u27B0'
        '\u24C2-\U0001F251'
    ),
    'chinese': (
        '\u4E00-\u9FFF'
        '\u3400-\u4DBF'
        '\U00020000-\U0002A6DF'
        '\U0002A700-\U0002B73F'
        '\U0002B740-\U0002B81F'
        '\U0002B820-\U0002CEAF'
        '\uF900-\uFAFF'
        '\U0002F800-\U0002FA1F'
    ),
}


@cache
def build_pattern(white_list):

    allowed_parts = ['\x00-\x7F']
    for name in white_list:
        if name in WHITE_LIST_REGEX_PARTS:
            allowed_parts.append(WHITE_LIST_REGEX_PARTS[name])
    allowed_class = ''.join(allowed_parts)
    pattern = f'[^{allowed_class}]'
    return re.compile(pattern)

def has_non_ascii(text, white_list=('common_symbols', 'emoji', 'chinese', 'chinese_punct')):
    pattern = build_pattern(white_list)
    return bool(pattern.search(text))

def has_repeat(token, remember_n_words=5, patience_max=10):
    record_words = []
    patience = patience_max
    for char in token:
        if char not in record_words:
            record_words += [char]
            if len(record_words) > remember_n_words:
                record_words = record_words[1:]
            patience = patience_max
        else:
            patience -= 1
            if patience <= 0:
                return True
    return False

def repetition_penalty_reward_scalar(completion, detail=False):

    if detail:
        result = {
            'has_non_ascii': has_non_ascii(completion),
            'has_repeat': has_repeat(completion.split(), remember_n_words=5, patience_max=10),
            'has_repeat_x': has_repeat(completion, remember_n_words=4, patience_max=200),
            'has_wrong_sp_token': '<|im_start|>' in completion,
            # 'non_ascii': {ch for ch in completion if ord(ch) > 127}
        }
        if has_non_ascii(completion):
            for char in completion:
                if has_non_ascii(char):
                    print(f"---")
                    print(f"found non-ascii char: {char} ord={ord(char)}")

        return result

    if '<|im_start|>' in completion:
        return -1.0

    # if has_non_ascii(completion):
    #     return -1.0

    if has_repeat(completion.split(), remember_n_words=5, patience_max=10):
        return -1.0

    if has_repeat(completion, remember_n_words=4, patience_max=200):
        return -1.0

    return 0

def repetition_penalty_reward_scalar_debug(completion):
    for i in range(len(completion)):
        p = completion[:i]
        result = repetition_penalty_reward_scalar(p)
        if result != 0:
            return completion
    return ""






































































































