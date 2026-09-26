"""
anytool_agent/enumeration/http_enum.py
Module: http_enum.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from enum import Enum

class HttpEnum(str, Enum):
    """
    An enumeration for HTTP methods, providing string representations for GET and POST.

    Attributes:
        GET (str): The string representation for the HTTP GET method.
        POST (str): The string representation for the HTTP POST method.
    """
    GET = "get"  #  Defines the string value for the GET method
    POST = "post"  #  Defines the string value for the POST method
