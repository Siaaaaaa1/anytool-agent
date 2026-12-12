import re
from difflib import SequenceMatcher

def calculate_text_similarity(text1: str, text2: str) -> float:

    if not text1 and not text2:
        return 1.0
    if not text1 or not text2:
        return 0.0

    norm1 = normalize_for_similarity(text1)
    norm2 = normalize_for_similarity(text2)

    similarity = SequenceMatcher(None, norm1, norm2).ratio()

    return similarity

def normalize_for_similarity(text: str) -> str:

    if not text:
        return ""

    normalized = text.lower()

    normalized = re.sub(r'\d{4}-\d{2}-\d{2}[t\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?z?', '<timestamp>', normalized)
    normalized = re.sub(r'\d{4}-\d{2}-\d{2}', '<date>', normalized)
    normalized = re.sub(r'\d{2}:\d{2}:\d{2}', '<time>', normalized)

    normalized = re.sub(r'\d{10,}', '<unix_timestamp>', normalized)

    normalized = re.sub(r'[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}', '<uuid>', normalized)
    normalized = re.sub(r'[a-f0-9]{32}', '<hash_id>', normalized)
    normalized = re.sub(r'[a-zA-Z0-9]{20,}', '<long_id>', normalized)

    normalized = re.sub(r'(?<!\d)19\d{2}|20\d{2}(?!\d)', '<year>', normalized)

    normalized = re.sub(r'https?://[^\s]+', '<url>', normalized)
    normalized = re.sub(r'www\.[^\s]+', '<url>', normalized)

    normalized = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '<email>', normalized)

    normalized = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '<phone>', normalized)

    normalized = re.sub(r'\s+', ' ', normalized)
    normalized = normalized.strip()

    return normalized

def is_observation_similar(obs1: str, obs2: str, threshold: float = 0.95) -> bool:

    similarity = calculate_text_similarity(obs1, obs2)
    return similarity >= threshold

def is_api_response_similar(response1: str, response2: str, threshold: float = 0.90) -> bool:

    similarity = calculate_text_similarity(response1, response2)
    return similarity >= threshold
