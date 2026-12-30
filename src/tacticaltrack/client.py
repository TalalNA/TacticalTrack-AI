"""Small synchronous HTTP adapter for Python backends; no UI or sensor transport.

Reuse this client with the integration service's URL, never the console's URL.
Other backend languages can implement the same contract from /openapi.json.
"""

import json
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen


class AIServiceError(RuntimeError):
    def __init__(self, status_code, detail):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"AI service HTTP {status_code}: {detail}")


class AIClient:
    def __init__(self, base_url="http://127.0.0.1:8002", timeout=10):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @staticmethod
    def _player(player_id):
        return f"/v1/players/{quote(str(player_id), safe='')}"

    def _session(self, player_id, session_id):
        return f"{self._player(player_id)}/sessions/{quote(str(session_id), safe='')}"

    def _request(self, method, path, body=None):
        request = Request(
            self.base_url + path,
            data=json.dumps(body, allow_nan=False).encode()
            if body is not None
            else None,
            method=method,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as error:
            raw = error.read().decode(errors="replace")
            try:
                detail = json.loads(raw).get("detail", raw)
            except (ValueError, AttributeError):
                detail = raw
            raise AIServiceError(error.code, detail) from error

    def configure(self, player_id, settings):
        return self._request("PUT", f"{self._player(player_id)}/settings", settings)

    def start(self, player_id, session_id, *, mode="training"):
        return self._request(
            "POST",
            f"{self._player(player_id)}/sessions",
            {"session_id": session_id, "mode": mode},
        )

    def analyze(self, player_id, session_id, samples, *, feedback=None):
        return self._request(
            "POST",
            f"{self._session(player_id, session_id)}/windows",
            {"samples": samples, "feedback": feedback or {}},
        )

    def report(self, player_id, session_id, timestamp_s, fatigue_0_10):
        return self._request(
            "POST",
            f"{self._session(player_id, session_id)}/reports",
            {"sample_end_timestamp_s": timestamp_s, "fatigue_0_10": fatigue_0_10},
        )

    def finish(self, player_id, session_id):
        return self._request("POST", f"{self._session(player_id, session_id)}/finish")

    def learning(self, player_id):
        return self._request("GET", f"{self._player(player_id)}/learning")

    def job(self, job_id):
        return self._request("GET", f"/v1/training-jobs/{quote(str(job_id), safe='')}")
