 
"""Serve the California House Prediction web app."""

import argparse
import json
import logging
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

WEB_DIR = Path(__file__).resolve().parent
MODEL_DIR = WEB_DIR.parent / "model"
sys.path.insert(0, str(MODEL_DIR))

from predict_house_price import DEMO_VALUES
from step_04_predict_price import load_model, predict_price


# Public cloud hosting
HOST = "0.0.0.0"

MAX_REQUEST_BYTES = 16_384

# Website files and house image
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/assets/california-homes.webp": (
        "assets/california-homes.webp",
        "image/webp",
    ),
}

CONTENT_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
    "object-src 'none'; base-uri 'none'; form-action 'self'"
)


def reject_constant(value):
    """Reject non-finite number tokens outside the JSON specification."""
    raise ValueError(f"Invalid JSON number {value}")


class HousingHandler(BaseHTTPRequestHandler):

    def send_content(self, status, data, content_type, *, allow=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CONTENT_POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")

        if allow:
            self.send_header("Allow", allow)

        self.end_headers()

        if self.command != "HEAD":
            self.wfile.write(data)

    def send_json(self, status, data, *, allow=None):
        body = json.dumps(data, allow_nan=False).encode("utf-8")

        self.send_content(
            status,
            body,
            "application/json; charset=utf-8",
            allow=allow,
        )

    def do_GET(self):
        path = self.path.partition("?")[0]

        if path == "/api/demo":
            self.send_json(HTTPStatus.OK, DEMO_VALUES)

        elif path == "/api/predict":
            self.send_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {"error": "Send a POST request to make a prediction."},
                allow="POST",
            )

        elif path in STATIC_FILES:
            self.serve_static(path)

        else:
            self.send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "This page could not be found."},
            )

    do_HEAD = do_GET

    def serve_static(self, path):
        filename, content_type = STATIC_FILES[path]

        try:
            data = (WEB_DIR / filename).read_bytes()

        except FileNotFoundError:
            data = self.server.static_assets[path]

        self.send_content(
            HTTPStatus.OK,
            data,
            content_type,
        )

    def do_POST(self):
        path = self.path.partition("?")[0]

        if path in STATIC_FILES or path == "/api/demo":
            self.send_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {"error": "This address accepts GET and HEAD requests."},
                allow="GET, HEAD",
            )
            return

        if path != "/api/predict":
            self.send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "This page could not be found."},
            )
            return

        if self.headers.get_content_type() != "application/json":
            self.send_json(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                {"error": "Send the request as JSON."},
            )
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))

        except ValueError:
            length = 0

        if length <= 0:
            self.send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "A JSON request body is required."},
            )
            return

        if length > MAX_REQUEST_BYTES:
            self.send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": "This request is too large."},
            )
            return

        try:
            body = self.rfile.read(length).decode("utf-8")
            values = json.loads(
                body,
                parse_constant=reject_constant,
            )

        except (ValueError, RecursionError):
            self.send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "The request must contain valid JSON."},
            )
            return

        if not isinstance(values, dict):
            self.send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Send the request as a JSON object."},
            )
            return

        self.predict_home(values)

    def predict_home(self, values):

        try:
            with self.server.prediction_lock:
                price = predict_price(
                    values,
                    self.server.model_bundle,
                )

        except ValueError as error:
            self.send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": str(error)},
            )

        except Exception:
            logging.exception(
                "The housing model could not complete the prediction."
            )

            self.send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {
                    "error": "The model could not complete the prediction. Please try again."
                },
            )

        else:
            self.send_json(
                HTTPStatus.OK,
                {"price": price},
            )


class PredictionServer(ThreadingHTTPServer):

    def __init__(self, port, model_bundle):

        self.model_bundle = model_bundle

        self.static_assets = {
            path: (WEB_DIR / filename).read_bytes()
            for path, (filename, _) in STATIC_FILES.items()
        }

        self.prediction_lock = Lock()

        super().__init__((HOST, port), HousingHandler)


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Local port (default 8000).",
    )

    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the app in your browser.",
    )

    args = parser.parse_args()

    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    try:
        model_bundle = load_model()

        predict_price(DEMO_VALUES, model_bundle)

        with PredictionServer(args.port, model_bundle) as server:

            url = f"http://{HOST}:{server.server_port}/"

            print(
                f"California House Prediction is running at {url}",
                flush=True,
            )

            print("Press Ctrl+C to stop.", flush=True)

            if args.open:
                webbrowser.open(url)

            try:
                server.serve_forever()

            except KeyboardInterrupt:
                print("\nStopped California House Prediction.")

    except (OSError, ValueError) as error:
        parser.exit(
            1,
            f"Could not start California House Prediction. {error}\n",
        )


if __name__ == "__main__":
    main()
