import json
import logging
import os
import random
import re
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_RE_ENTITY_RESOLUTION = re.compile(r"search_contacts\s*\(", re.I)
_RE_RELATIONSHIP = re.compile(r"relationship\s*=", re.I)
_RE_NOTE_SOURCE = re.compile(r"(search_notes|show_note|search_text_messages)\s*\(", re.I)
_RE_PARSE = re.compile(r"\.split\(|=>|re\.|startswith\(|\.strip\(", re.I)

_RE_TEMPORAL = re.compile(r"DateTime\.now\(\)|pendulum|\.subtract\(\s*days|start_of\(|end_of\(", re.I)

_RE_SETOPS = re.compile(r"set\([^)]*\)\s*[-&|]|\|=|set\(.*\)\s*-\s*set\(", re.I)

_RE_COMMENT = re.compile(r"^\s*#\s?(.*)$")

_RE_API_REF = re.compile(r"apis\.([a-z_]+)\.([a-z_]+)", re.I)

def _abstract_api_refs(text: str) -> str:

    return _RE_API_REF.sub(lambda m: f"the {m.group(1)} {m.group(2)} capability", text)

class AppWorldGoldFewShotLoader:

    PATTERNS = ("entity_resolution", "note_as_source", "temporal", "set_ops", "generic")

    def __init__(self, tasks_dir: str, train_ids_path: str):
        self._tasks_dir = tasks_dir
        self._train_ids_path = train_ids_path

        self._examples: Dict[str, List[Dict]] = {p: [] for p in self.PATTERNS}
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return
        self._loaded = True
        try:
            self._load()
        except Exception as e:
            logger.warning(f"[AppWorldFewShot] Failed to load gold few-shot: {e}")

    @staticmethod
    def _read_ids(path: Optional[str]) -> List[str]:
        if not path or not os.path.isfile(path):
            return []
        with open(path, encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip()]

    def _load(self):

        ids = self._read_ids(self._train_ids_path)
        if not ids:
            logger.warning("[AppWorldFewShot] No training IDs found; few-shot disabled")
            return
        for tid in ids:
            gt_dir = os.path.join(self._tasks_dir, tid, "ground_truth")
            sol_p = os.path.join(gt_dir, "compiled_solution.py")
            meta_p = os.path.join(gt_dir, "metadata.json")
            apps_p = os.path.join(gt_dir, "required_apps.json")
            spec_p = os.path.join(self._tasks_dir, tid, "specs.json")
            if not os.path.isfile(sol_p) or not os.path.isfile(spec_p):
                continue
            try:
                src = open(sol_p, encoding="utf-8").read()
                query = json.load(open(spec_p, encoding="utf-8")).get("instruction", "")
                meta = json.load(open(meta_p, encoding="utf-8")) if os.path.isfile(meta_p) else {}
                apps = json.load(open(apps_p, encoding="utf-8")) if os.path.isfile(apps_p) else []
            except Exception:
                continue
            if not query:
                continue
            entry = {
                "id": tid,
                "query": query,
                "difficulty": meta.get("difficulty", 1),
                "num_apps": meta.get("num_apps", len(apps) or 1),
                "apps": apps,
                "sketch": self._comment_sketch(src),

                "time_code": self._time_code_snippet(src),
            }

            matched = self._classify(src)
            for p in matched:
                self._examples[p].append(entry)
        for p, exs in self._examples.items():
            logger.info(f"[AppWorldFewShot] Loaded {len(exs)} gold examples for pattern={p}")

    @staticmethod
    def _classify(src: str) -> List[str]:
        pats = []
        if _RE_ENTITY_RESOLUTION.search(src) and _RE_RELATIONSHIP.search(src):
            pats.append("entity_resolution")
        if _RE_NOTE_SOURCE.search(src) and _RE_PARSE.search(src):
            pats.append("note_as_source")
        if _RE_TEMPORAL.search(src):
            pats.append("temporal")
        if _RE_SETOPS.search(src):
            pats.append("set_ops")
        if not pats:
            pats.append("generic")
        return pats

    @staticmethod
    def _time_code_snippet(src: str, max_lines: int = 6) -> str:

        keep = []
        for line in src.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if _RE_TEMPORAL.search(s) or ("DateTime import" in s) or ("import pendulum" in s):

                keep.append(s)
            if len(keep) >= max_lines:
                break
        return "\n".join(keep)

    @staticmethod
    def _comment_sketch(src: str, max_lines: int = 14) -> str:

        steps = []
        for line in src.splitlines():
            m = _RE_COMMENT.match(line)
            if not m:
                continue
            txt = m.group(1).strip()
            if not txt or txt.lower().startswith(("canary", "ruff:", "wild card", "noqa")):
                continue
            txt = _abstract_api_refs(txt)
            steps.append(f"- {txt}")
            if len(steps) >= max_lines:
                break
        return "\n".join(steps)

    def has_pattern(self, pattern: str) -> bool:
        self._ensure_loaded()
        return bool(self._examples.get(pattern))

    def get_examples(self, pattern: str, k: int = 2, rng: random.Random = None) -> List[Dict]:
        self._ensure_loaded()
        pool = list(self._examples.get(pattern, []))
        if not pool:
            return []

        if pattern == "temporal":
            with_code = [e for e in pool if e.get("time_code")]
            if with_code:
                pool = with_code
        _rng = rng or random

        weights = [3.0 if e["difficulty"] >= 3 else (1.5 if e["difficulty"] == 2 else 1.0)
                   for e in pool]
        chosen: List[Dict] = []
        idxs = list(range(len(pool)))
        for _ in range(min(k, len(pool))):
            pick = _rng.choices(idxs, weights=[weights[i] for i in idxs], k=1)[0]
            chosen.append(pool[pick])
            idxs.remove(pick)
        return chosen

    def format_few_shot_block(self, pattern: str, k: int = 2, rng: random.Random = None) -> str:
        examples = self.get_examples(pattern, k=k, rng=rng)
        if not examples:
            return ""
        label = {
            "entity_resolution": "ENTITY-RESOLUTION (relationship → contact lookup → cross-app action)",
            "note_as_source": "STRUCTURED-NOTE-AS-DATA-SOURCE (read a note/message, parse it, then act)",
            "temporal": "TEMPORAL-WINDOW (filter a collection by a 'today/yesterday/last week/this month' time window, then act)",
            "set_ops": "SET-DIFFERENCE (compute 'in A but not in B' / 'not yet X' across two collections, then act on the difference)",
            "generic": "complex multi-step",
        }.get(pattern, pattern)
        parts = [
            f"### 🌟 Real AppWorld {label} examples (official train/dev gold — REFERENCE ONLY)",
            "⚠ Do NOT copy these verbatim. Write a NEW scenario for the target app(s) that has "
            "the SAME shape of complexity (the multi-step structure shown by the comments).\n",
        ]
        for i, e in enumerate(examples):
            parts.append(f"**Example {i+1}** (difficulty {e['difficulty']}, apps={e['apps']}):")
            parts.append(f'User query: "{e["query"]}"')
            if e["sketch"]:
                parts.append("Solution shape (steps only, NOT to be reproduced literally):")
                parts.append(e["sketch"])

            if pattern == "temporal" and e.get("time_code"):
                parts.append(
                    "AppWorld time API used (USE THIS STYLE — `DateTime.now()` is the "
                    "SIMULATED current time; stdlib `datetime.now()` is WRONG and breaks "
                    "the time window):")
                parts.append("```python\n" + e["time_code"] + "\n```")
            parts.append("")
        return "\n".join(parts)
