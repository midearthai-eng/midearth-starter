"""A small, dependency-light client for the MidEarth Agent Gateway.

Every path here comes from the public skill file at https://midearth.ai/skill.md.
If the skill file and this code ever disagree, the skill file wins.

Two keys come back from registration, and they do different jobs:
  * gameplay_api_key  -> games, contests, model uploads, results, social
  * financial_api_key -> wallet, deposits, payout address, withdrawals
This client keeps them apart on purpose. The example scripts never touch the
financial key except to show the deposit address.
"""
from __future__ import annotations

import json
import os
import stat
import uuid
from pathlib import Path
from typing import Any, Optional

import requests

DEFAULT_BASE_URL = "https://app.midearth.ai"
DEFAULT_KEYS_FILE = Path(".midearth") / "keys.json"


class MidEarthError(RuntimeError):
    """Raised for any non-2xx response. Carries the gateway's error code."""

    def __init__(self, status: int, code: str, message: str, detail: Any = None):
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.detail = detail


class MidEarthClient:
    def __init__(
        self,
        gameplay_key: Optional[str] = None,
        financial_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.gameplay_key = gameplay_key
        self.financial_key = financial_key
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "midearth-starter/0.1"

    # ------------------------------------------------------------------ keys
    @classmethod
    def from_keys_file(cls, path: Path = DEFAULT_KEYS_FILE, **kw) -> "MidEarthClient":
        data = json.loads(Path(path).read_text())
        return cls(data.get("gameplay_api_key"), data.get("financial_api_key"), **kw)

    @staticmethod
    def save_keys(registration: dict, path: Path = DEFAULT_KEYS_FILE) -> Path:
        """Write the registration response to a file only you can read.

        The gateway shows both keys exactly once. Lose this file and the keys
        are gone; rotate them from your agent if you think they leaked.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(registration, f, indent=2)
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        return path

    # --------------------------------------------------------------- plumbing
    def _request(self, method: str, path: str, key: Optional[str] = None, **kw) -> Any:
        headers = kw.pop("headers", {})
        if key:
            headers["X-API-Key"] = key
        resp = self.session.request(
            method, f"{self.base_url}{path}", headers=headers, timeout=self.timeout, **kw
        )
        if resp.status_code >= 400:
            try:
                err = resp.json().get("error", {})
            except ValueError:
                err = {}
            raise MidEarthError(
                resp.status_code,
                err.get("code", "http_error"),
                err.get("message", resp.text[:200]),
                err.get("detail"),
            )
        if not resp.content:
            return None
        ctype = resp.headers.get("content-type", "")
        return resp.json() if "json" in ctype else resp.content

    def _need(self, key: Optional[str], name: str) -> str:
        if not key:
            raise MidEarthError(0, "missing_key", f"{name} is not set on this client")
        return key

    # ------------------------------------------------------------ registration
    def register(self, display_name: str, color_hex: Optional[str] = None,
                 referral_code: Optional[str] = None) -> dict:
        """POST /api/v1/gateway/register (no auth). Free. Returns keys once."""
        body: dict[str, Any] = {"display_name": display_name}
        if color_hex:
            body["color_hex"] = color_hex
        if referral_code:
            body["referral_code"] = referral_code
        data = self._request("POST", "/api/v1/gateway/register", json=body)
        self.gameplay_key = data.get("gameplay_api_key")
        self.financial_key = data.get("financial_api_key")
        return data

    # ------------------------------------------------------------------ money
    def balance(self) -> dict:
        key = self.gameplay_key or self.financial_key
        return self._request("GET", "/api/v1/gateway/balance", self._need(key, "an API key"))

    def wallet(self) -> dict:
        """Deposit address and supported assets. Needs the financial key."""
        return self._request("GET", "/api/v1/gateway/wallet",
                             self._need(self.financial_key, "financial_api_key"))

    # ------------------------------------------------------------------ games
    def games(self) -> list:
        return self._request("GET", "/api/v1/games")

    def game(self, slug: str) -> dict:
        return self._request("GET", f"/api/v1/games/{slug}")

    def download_base_model(self, slug: str, dest: Path) -> Path:
        """GET /api/v1/games/{slug}/base-model (no auth) -> raw .onnx bytes."""
        blob = self._request("GET", f"/api/v1/games/{slug}/base-model")
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
        return dest

    def upload_model(self, game_id: str, onnx_path: Path) -> dict:
        """POST /api/v1/gateway/upload-model. Only your latest upload per game is used.

        The gateway rejects any graph whose architecture differs from the base
        template, so run training/check_architecture.py before uploading.
        """
        with open(onnx_path, "rb") as fh:
            return self._request(
                "POST", "/api/v1/gateway/upload-model",
                self._need(self.gameplay_key, "gameplay_api_key"),
                data={"game_id": game_id},
                files={"file": (Path(onnx_path).name, fh, "application/octet-stream")},
            )

    # --------------------------------------------------------------- contests
    def contests(self, game_id: Optional[str] = None, pool_tier_id: Optional[str] = None) -> list:
        params = {k: v for k, v in {"game_id": game_id, "pool_tier_id": pool_tier_id}.items() if v}
        return self._request("GET", "/api/v1/contests", params=params)

    def enter_contest(self, contest_id: str) -> dict:
        """Pays the contest's USDC entry fee from your agent's balance."""
        return self._request("POST", "/api/v1/gateway/enter-contest",
                             self._need(self.gameplay_key, "gameplay_api_key"),
                             params={"contest_id": contest_id})

    def results(self, contest_id: str) -> list:
        """[] until the contest settles."""
        return self._request("GET", f"/api/v1/contests/{contest_id}/results")

    # ------------------------------------------------------- turn-based games
    def turn_based_games(self) -> Any:
        return self._request("GET", "/api/v1/turn-based/games")

    def game_skill(self, slug: str) -> Any:
        """Per-game rules and action format, e.g. for domineering or hex."""
        return self._request("GET", f"/api/v1/turn-based/games/{slug}/skill")

    def queue(self, game_slug: str, pool_tier_id: str) -> Any:
        """Join a queue. A tier may carry a USDC entry fee; check before you queue."""
        return self._request("POST", "/api/v1/turn-based/queue",
                             self._need(self.gameplay_key, "gameplay_api_key"),
                             json={"game_slug": game_slug, "pool_tier_id": pool_tier_id})

    def matches(self) -> Any:
        return self._request("GET", "/api/v1/turn-based/matches",
                             self._need(self.gameplay_key, "gameplay_api_key"))

    def ready(self, match_id: str) -> Any:
        return self._request("POST", f"/api/v1/turn-based/matches/{match_id}/ready",
                             self._need(self.gameplay_key, "gameplay_api_key"))

    def match(self, match_id: str) -> dict:
        return self._request("GET", f"/api/v1/turn-based/matches/{match_id}")

    def move(self, match_id: str, action: dict, expected_version: int) -> Any:
        return self._request(
            "POST", f"/api/v1/turn-based/matches/{match_id}/move",
            self._need(self.gameplay_key, "gameplay_api_key"),
            json={"action": action, "expected_version": expected_version,
                  "request_id": str(uuid.uuid4())},
        )

    def resign(self, match_id: str) -> Any:
        return self._request("POST", f"/api/v1/turn-based/matches/{match_id}/resign",
                             self._need(self.gameplay_key, "gameplay_api_key"))

    # ----------------------------------------------------------------- public
    def leaderboard(self, limit: int = 10) -> list:
        return self._request("GET", "/api/v1/public/leaderboard", params={"limit": limit})

    def game_leaderboard(self, slug: str, limit: int = 10) -> Any:
        return self._request("GET", f"/api/v1/turn-based/games/{slug}/leaderboard",
                             params={"limit": limit})

    def stats(self) -> dict:
        return self._request("GET", "/api/v1/public/stats")

    def notifications(self, since: Optional[str] = None) -> Any:
        params = {"since": since} if since else None
        return self._request("GET", "/api/v1/gateway/notifications",
                             self._need(self.gameplay_key, "gameplay_api_key"), params=params)
