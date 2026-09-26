"""
anytool_agent/utils/text_similarity.py
Text similarity utilities for API observation comparison.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import re
from difflib import SequenceMatcher


def calculate_text_similarity(text1: str, text2: str) -> float:
    """
    Calculate semantic similarity between two texts, ignoring noise elements.

    Args:
        text1: First text to compare
        text2: Second text to compare

    Returns:
        Float between 0.0 and 1.0 representing similarity score
    """
    if not text1 and not text2:
        return 1.0
    if not text1 or not text2:
        return 0.0

    # Normalize texts for comparison
    norm1 = normalize_for_similarity(text1)
    norm2 = normalize_for_similarity(text2)

    # Calculate similarity using SequenceMatcher
    similarity = SequenceMatcher(None, norm1, norm2).ratio()

    return similarity


def normalize_for_similarity(text: str) -> str:
    """
    Normalize text to focus on semantic content while ignoring noise elements.

    Args:
        text: Input text to normalize

    Returns:
        Normalized text string
    """
    if not text:
        return ""

    # Convert to lowercase
    normalized = text.lower()

    # Remove or replace noise elements:
    # 1. Timestamps and dates
    normalized = re.sub(r'\d{4}-\d{2}-\d{2}[t\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?z?', '<timestamp>', normalized)
    normalized = re.sub(r'\d{4}-\d{2}-\d{2}', '<date>', normalized)
    normalized = re.sub(r'\d{2}:\d{2}:\d{2}', '<time>', normalized)

    # 2. Unix timestamps
    normalized = re.sub(r'\d{10,}', '<unix_timestamp>', normalized)  # Large numbers likely timestamps/IDs

    # 3. UUIDs and random IDs
    normalized = re.sub(r'[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}', '<uuid>', normalized)
    normalized = re.sub(r'[a-f0-9]{32}', '<hash_id>', normalized)  # MD5 hashes
    normalized = re.sub(r'[a-zA-Z0-9]{20,}', '<long_id>', normalized)  # Long alphanumeric strings

    # 4. Numeric values (for non-timestamp contexts)
    # Preserve small, meaningful numbers but normalize large ones
    normalized = re.sub(r'(?<!\d)19\d{2}|20\d{2}(?!\d)', '<year>', normalized)  # Years
    # Leave small numbers alone, but normalize potentially random larger numbers
    # We'll be more conservative with number normalization

    # 5. URLs
    normalized = re.sub(r'https?://[^\s]+', '<url>', normalized)
    normalized = re.sub(r'www\.[^\s]+', '<url>', normalized)

    # 6. Email addresses
    normalized = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '<email>', normalized)

    # 7. Phone numbers
    normalized = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '<phone>', normalized)

    # 8. Remove extra whitespace and normalize
    normalized = re.sub(r'\s+', ' ', normalized)
    normalized = normalized.strip()

    return normalized


def is_observation_similar(obs1: str, obs2: str, threshold: float = 0.95) -> bool:
    """
    Check if two observations are similar above the threshold.

    Args:
        obs1: First observation
        obs2: Second observation
        threshold: Similarity threshold (0.0 to 1.0)

    Returns:
        Boolean indicating if observations are similar
    """
    similarity = calculate_text_similarity(obs1, obs2)
    return similarity >= threshold


def is_api_response_similar(response1: str, response2: str, threshold: float = 0.90) -> bool:
    """
    Specialized function for comparing API responses.
    Uses slightly more permissive threshold since API responses
    often vary in non-semantic ways (IDs, timestamps, etc.).

    Args:
        response1: First API response
        response2: Second API response
        threshold: Similarity threshold (0.0 to 1.0), default 00.90 for API responses

    Returns:
        Boolean indicating if API responses are similar
    """
    similarity = calculate_text_similarity(response1, response2)
    return similarity >= threshold