"""athena-web: serves the frontend pages and forwards /api/* calls to athena-api,
so the browser talks to one address (no CORS setup needed). Exposes /metrics for Prometheus."""
import os
import time

import requests
from flask import Flask, Response, request, send_from_directory
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

API_URL = os.getenv("API_URL", "http://localhost:8000")
STATIC = os.path.join(os.path.dirname(__file__), "static")

# Request headers passed through to athena-api. Content-Type is passed as sent, so
# JSON bodies and file uploads (multipart/form-data) both arrive intact.
FORWARD_HEADERS = ("Content-Type", "Authorization", "X-API-Key")

# ---- Prometheus metrics ----------------------------------------------------
# Labels are kept to small, fixed sets (page names, HTTP methods, status codes) so
# Prometheus doesn't get a new time series for every order id or file name.
PAGE_VIEWS = Counter("athena_web_page_views_total", "Pages served", ["page"])
PROXY_REQUESTS = Counter("athena_web_proxy_requests_total", "API calls forwarded to athena-api",
                         ["method", "status"])
PROXY_LATENCY = Histogram("athena_web_proxy_latency_seconds", "Time to get an answer from athena-api")
PROXY_ERRORS = Counter("athena_web_proxy_errors_total", "API calls that could not reach athena-api")

KNOWN_PAGES = {"index.html", "login.html", "owner.html", "review.html", "alerts.html",
               "engineer.html", "drift.html", "models.html", "connect.html", "store.html"}

app = Flask(__name__, static_folder=None)


@app.route("/api/<path:path>", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
def proxy(path):
    headers = {h: request.headers[h] for h in FORWARD_HEADERS if h in request.headers}
    start = time.perf_counter()
    try:
        upstream = requests.request(request.method, f"{API_URL}/api/{path}", params=request.args,
                                    data=request.get_data(), headers=headers, timeout=30)
    except requests.RequestException:
        PROXY_ERRORS.inc()
        PROXY_REQUESTS.labels(request.method, "502").inc()
        return {"error": "athena-api is unreachable"}, 502
    PROXY_LATENCY.observe(time.perf_counter() - start)
    PROXY_REQUESTS.labels(request.method, str(upstream.status_code)).inc()
    return Response(upstream.content, upstream.status_code,
                    content_type=upstream.headers.get("Content-Type", "application/json"))


# Must be its own route: otherwise the catch-all below would look for a file called "metrics".
@app.get("/metrics")
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/")
def index():
    PAGE_VIEWS.labels("index.html").inc()
    return send_from_directory(STATIC, "index.html")


@app.get("/<path:name>")
def static_files(name):
    if name in KNOWN_PAGES:
        PAGE_VIEWS.labels(name).inc()
    return send_from_directory(STATIC, name)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 8080)))
