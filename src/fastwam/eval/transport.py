"""Bounded HTTP JSON and base64-PNG transport for FastWAM policy servers."""

import base64
import io
import json
import math
import threading
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ssl import SSLEOFError
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
from PIL import Image

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None

WORK_FINISHED_HEADER = "X-RBench-Work-Finished"
MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096
IMAGE_KEYS = ("main_rgb", "wrist_rgb", "left_wrist_rgb", "right_wrist_rgb")


class UnconfirmedRemoteWork(RuntimeError):
    """Raised when an HTTP policy client loses confirmation of completion."""


def remote_work_unconfirmed(error) -> bool:
    """Return True unless a structured server response confirms work finished."""
    seen = set()
    while isinstance(error, BaseException) and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, HTTPError):
            return not error.headers or error.headers.get(WORK_FINISHED_HEADER) != "1"
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and 400 <= status <= 599:
            headers = getattr(response, "headers", None)
            return not headers or headers.get(WORK_FINISHED_HEADER) != "1"
        if isinstance(
            error,
            (
                UnconfirmedRemoteWork,
                TimeoutError,
                EOFError,
                SSLEOFError,
                ConnectionResetError,
                ConnectionAbortedError,
                BrokenPipeError,
                HTTPException,
            ),
        ):
            return True
        if isinstance(error, URLError) and isinstance(error.reason, BaseException):
            error = error.reason
        else:
            error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return False


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _dumps(value) -> bytes:
    body = json.dumps(value, default=_json_default, allow_nan=False).encode("utf-8")
    if len(body) > MAX_BODY_BYTES:
        raise ValueError("JSON body exceeds the transport size limit")
    return body


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("JSON numbers must be finite")
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _loads(body: bytes) -> dict:
    value = json.loads(body, parse_float=_finite_float, parse_constant=_invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _encode_png(image: np.ndarray, key: str, *, use_cv2: bool = True) -> str:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or not 0 < image.shape[0] * image.shape[1] <= MAX_IMAGE_PIXELS
    ):
        raise ValueError(f"{key} must be a bounded HxWx3 uint8 RGB array")
    if use_cv2 and _cv2 is not None:
        ok, png = _cv2.imencode(".png", _cv2.cvtColor(image, _cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError(f"Could not encode {key}")
        return base64.b64encode(png).decode("ascii")
    buf = io.BytesIO()
    Image.fromarray(image, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_png(data: str, key: str, *, use_cv2: bool = True) -> np.ndarray:
    png = base64.b64decode(data, validate=True)
    if len(png) < 33 or png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG in {key}")
    width = int.from_bytes(png[16:20], "big")
    height = int.from_bytes(png[20:24], "big")
    if not 0 < width * height <= MAX_IMAGE_PIXELS:
        raise ValueError(f"{key} exceeds the image size limit")
    if use_cv2 and _cv2 is not None:
        image = _cv2.imdecode(np.frombuffer(png, dtype=np.uint8), _cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint8 or image.shape != (height, width, 3):
            raise ValueError(f"{key} must encode an 8-bit RGB image")
        return _cv2.cvtColor(image, _cv2.COLOR_BGR2RGB)
    with Image.open(io.BytesIO(png)) as img:
        if img.mode != "RGB":
            raise ValueError(f"{key} must encode an 8-bit RGB image")
        arr = np.asarray(img, dtype=np.uint8)
    if arr.shape != (height, width, 3):
        raise ValueError(f"{key} must encode an 8-bit RGB image")
    return arr.copy()


def _encode_observation(observation: dict) -> dict:
    if not isinstance(observation, dict):
        raise ValueError("Observation must be a dictionary")
    encoded = dict(observation)
    for key in IMAGE_KEYS:
        image = encoded.get(key)
        if image is None:
            continue
        encoded[key] = {"encoding": "png", "data": _encode_png(image, key)}
    return encoded


def _decode_observation(observation: dict) -> dict:
    decoded = dict(observation)
    for key in IMAGE_KEYS:
        value = decoded.get(key)
        if value is None:
            continue
        if not isinstance(value, dict) or set(value) != {"encoding", "data"}:
            raise ValueError(f"{key} must contain a PNG encoding and data")
        if value["encoding"] != "png" or not isinstance(value["data"], str):
            raise ValueError(f"{key} must contain base64 PNG data")
        decoded[key] = _decode_png(value["data"], key)
    return decoded


def _read_body(stream, headers) -> bytes:
    lengths = headers.get_all("Content-Length", [])
    if len(lengths) != 1 or not lengths[0].isdigit() or headers.get("Transfer-Encoding"):
        raise ValueError("Expected one valid Content-Length and no Transfer-Encoding")
    length = int(lengths[0])
    if length > MAX_BODY_BYTES:
        raise ValueError("HTTP body exceeds the transport size limit")
    body = stream.read(length)
    if len(body) != length:
        raise ValueError("Incomplete HTTP body")
    return body


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        return None


class HttpPolicyClient:
    """Single-request HTTP client without implicit retries or redirects."""

    def __init__(self, endpoint: str, timeout_s: float = 30):
        if not isinstance(endpoint, str):
            raise ValueError("endpoint must be an HTTP(S) URL")
        parsed = urlsplit(endpoint)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.query
            or parsed.fragment
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise ValueError("endpoint must be an HTTP(S) URL without credentials, query or fragment")
        try:
            parsed.port
        except ValueError as exc:
            raise ValueError("endpoint has an invalid port") from exc
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        self.endpoint = endpoint.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._opener = build_opener(_NoRedirect())

    def _request(self, path: str, payload: dict | None = None) -> dict:
        body = None if payload is None else _dumps(payload)
        request = Request(
            self.endpoint + path,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="GET" if payload is None else "POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                result = _loads(_read_body(response, response.headers))
        except HTTPError as exc:
            try:
                with exc:
                    detail = _loads(_read_body(exc, exc.headers)).get("error", exc.reason)
            except (ValueError, OSError, HTTPException):
                detail = exc.reason
            raise RuntimeError(f"Policy HTTP {exc.code}: {detail}") from exc
        except (URLError, OSError, ValueError, HTTPException) as exc:
            raise RuntimeError(f"Policy request failed: {exc}") from exc
        if "error" in result:
            raise RuntimeError(f"Policy inference failed: {result['error']}")
        return result

    def metadata(self) -> dict:
        """Fetch server protocol and contract metadata."""
        return self._request("/metadata")

    def infer(self, observation: dict) -> dict:
        """Encode observation images and run one remote inference step."""
        return self._request("/infer", _encode_observation(observation))


def make_server(host: str, port: int, backend, metadata: dict) -> ThreadingHTTPServer:
    """Create a serialized HTTP policy server exposing /metadata and /infer."""
    metadata_body = _dumps(metadata)
    _loads(metadata_body)
    inference_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send(self, status: int, body: bytes, *, work_finished: bool = False):
            self.send_response(status)
            if work_finished:
                self.send_header(WORK_FINISHED_HEADER, "1")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path == "/metadata":
                self._send(200, metadata_body)
            else:
                self._send(404, _dumps({"error": "Unknown policy endpoint"}), work_finished=True)

        def do_POST(self):
            if self.path != "/infer":
                self._send(404, _dumps({"error": "Unknown policy endpoint"}), work_finished=True)
                return
            try:
                self.connection.settimeout(30)
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected application/json")
                observation = _decode_observation(_loads(_read_body(self.rfile, self.headers)))
            except (ValueError, OSError) as exc:
                self._send(400, _dumps({"error": str(exc)}), work_finished=True)
                return
            try:
                with inference_lock:
                    result = backend(observation)
                    if not isinstance(result, dict):
                        raise ValueError("Policy backend must return a dictionary")
                    body = _dumps(result)
            except Exception as exc:
                self._send(
                    500,
                    _dumps({"error": f"{type(exc).__name__}: {str(exc)[:2000]}"}),
                    work_finished=not remote_work_unconfirmed(exc),
                )
                return
            self._send(200, body)

    return ThreadingHTTPServer((host, port), Handler)
