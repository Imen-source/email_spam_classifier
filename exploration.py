"""Compatibility shim for `import exploration`.

Prefer the canonical implementation in `src.preprocess.clean_text`.
If that isn't importable (e.g. during quick ad-hoc runs), try to import
from `notebooks.exploration`. If neither is available, provide a
lightweight fallback implementation so imports never fail at collection time.
"""
from typing import Callable
import importlib
import os


def _local_clean_text(text: str) -> str:
	import re
	if not isinstance(text, str):
		text = str(text)
	text = text.lower()
	text = re.sub(r'http\S+|www\S+|https\S+', '', text)
	text = re.sub(r'\S+@\S+', '', text)
	text = re.sub(r'[^a-z\s]', ' ', text)
	text = re.sub(r'\s+', ' ', text).strip()
	return text


clean_text: Callable[[str], str]

try:
	# Prefer the project's preprocessing module
	from src.preprocess import clean_text  # type: ignore
except Exception:
	try:
		# If that fails, try notebooks/exploration (may work if top-level package)
		spec = importlib.util.find_spec("notebooks.exploration")
		if spec is not None:
			mod = importlib.import_module("notebooks.exploration")
			clean_text = getattr(mod, "clean_text")
		else:
			raise ImportError
	except Exception:
		# Last resort: fallback implementation
		clean_text = _local_clean_text

__all__ = ["clean_text"]
