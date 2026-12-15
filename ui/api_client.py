"""Thin HTTP client shared by the Streamlit pages."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000")


def _raise(r: requests.Response) -> requests.Response:
    if not r.ok:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:  # noqa: BLE001
            detail = r.text
        raise RuntimeError(f"{r.status_code}: {detail}")
    return r


def health() -> dict:
    return _raise(requests.get(f"{API_URL}/health", timeout=5)).json()


def configs() -> list[str]:
    return _raise(requests.get(f"{API_URL}/configs", timeout=5)).json()["configs"]


def documents() -> list[dict]:
    return _raise(requests.get(f"{API_URL}/documents", timeout=10)).json()


def upload(name: str, data: bytes) -> dict:
    return _raise(
        requests.post(f"{API_URL}/documents", files={"file": (name, data, "application/pdf")}, timeout=300)
    ).json()


def query(payload: dict) -> dict:
    return _raise(requests.post(f"{API_URL}/query", json=payload, timeout=300)).json()


def stream(payload: dict) -> Iterator[dict]:
    with requests.post(f"{API_URL}/query/stream", json=payload, stream=True, timeout=300) as r:
        _raise(r)
        for line in r.iter_lines(decode_unicode=True):
            if line and line.startswith("data: "):
                yield json.loads(line[6:])


def compare(payload: dict) -> dict:
    return _raise(requests.post(f"{API_URL}/compare", json=payload, timeout=600)).json()


def benchmark_runs() -> list[str]:
    return _raise(requests.get(f"{API_URL}/benchmark", timeout=10)).json()["runs"]


def benchmark(run_id: str) -> dict:
    return _raise(requests.get(f"{API_URL}/benchmark/{run_id}", timeout=30)).json()
