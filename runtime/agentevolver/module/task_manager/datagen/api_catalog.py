from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Set, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
DEFAULT_API_DOCS_DIR = os.path.join(
    os.environ.get("APPWORLD_ROOT", os.path.join(_REPO_ROOT, "env_service", "environments", "appworld")),
    "data", "api_docs", "standard",
)

CALL_RE = re.compile(r"apis\.([a-z_]+)\.([a-z_0-9]+)\s*\(")
_WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

_NON_STATE_WRITES = {
    "login", "logout", "send_verification_code", "send_password_reset_code",
    "show_account_passwords",
}

@dataclass
class ApiSpec:
    app: str
    name: str
    method: str
    description: str
    params: List[str] = field(default_factory=list)
    default_page_limit: Optional[int] = None

    @property
    def is_write(self) -> bool:
        return self.method in _WRITE_METHODS and self.name not in _NON_STATE_WRITES

    @property
    def is_paginated(self) -> bool:
        return "page_index" in self.params

class ApiCatalog:
    def __init__(self, api_docs_dir: str = DEFAULT_API_DOCS_DIR):
        self.api_docs_dir = api_docs_dir
        self.specs: Dict[Tuple[str, str], ApiSpec] = {}
        self.app_descriptions: Dict[str, str] = {}
        for fname in sorted(os.listdir(api_docs_dir)):
            if not fname.endswith(".json"):
                continue
            app = fname[:-5]
            with open(os.path.join(api_docs_dir, fname), encoding="utf-8") as f:
                docs = json.load(f)
            for name, spec in docs.items():
                params = spec.get("parameters") or []
                pnames = [p.get("name") for p in params if isinstance(p, dict)]
                page_limit = None
                for p in params:
                    if isinstance(p, dict) and p.get("name") == "page_limit":
                        page_limit = p.get("default")
                self.specs[(app, name)] = ApiSpec(
                    app=app,
                    name=name,
                    method=str(spec.get("method", "")).upper(),
                    description=spec.get("description", ""),
                    params=pnames,
                    default_page_limit=page_limit if isinstance(page_limit, int) else None,
                )

    @property
    def apps(self) -> List[str]:
        return sorted({a for a, _ in self.specs})

    def exists(self, app: str, name: str) -> bool:
        return (app, name) in self.specs

    def get(self, app: str, name: str) -> Optional[ApiSpec]:
        return self.specs.get((app, name))

    def apis_of(self, app: str) -> List[ApiSpec]:
        return [s for (a, _), s in sorted(self.specs.items()) if a == app]

    def calls_in(self, code: str) -> List[Tuple[str, str]]:
        return CALL_RE.findall(code or "")

    def unknown_calls(self, code: str) -> List[str]:
        return sorted({f"{a}.{n}" for a, n in self.calls_in(code) if not self.exists(a, n)})

    def write_calls(self, code: str) -> List[str]:
        out = []
        for a, n in self.calls_in(code):
            spec = self.get(a, n)
            if spec is not None and spec.is_write:
                out.append(f"{a}.{n}")
        return out

    def apps_in(self, code: str, include_supervisor: bool = False) -> Set[str]:
        skip = {"api_docs"} | (set() if include_supervisor else {"supervisor"})
        return {a for a, n in self.calls_in(code) if self.exists(a, n) and a not in skip}

    def catalog_text(self, apps: List[str]) -> str:

        lines = []
        for app in apps:
            specs = self.apis_of(app)
            if not specs:
                continue
            lines.append(f"## {app}")
            for s in specs:
                ps = ", ".join(p for p in s.params if p != "access_token")
                lines.append(f"- apis.{app}.{s.name}({ps}): {s.description}")
        return "\n".join(lines)

@lru_cache(maxsize=4)
def get_catalog(api_docs_dir: str = DEFAULT_API_DOCS_DIR) -> ApiCatalog:
    return ApiCatalog(api_docs_dir)
