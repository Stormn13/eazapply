import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

from core.states import ResumeState

SCRAPE_FAILED = 1
MIN_JD_TEXT_CHARS = 300
MAX_PAGE_BYTES = 3_000_000
FETCH_TIMEOUT_SECONDS = 15
MAX_REDIRECTS = 5
LOGIN_HINT = (
    "Sites behind a login (LinkedIn, for example) usually block this; "
    "try the job's page on the company's own careers site."
)


class ScrapeError(Exception):
    """The job page could not be fetched or read."""


def _check_public_url(url: str) -> None:
    """Allow only http(s) URLs that resolve to public addresses (no internal network access)."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ScrapeError("Enter a full http:// or https:// link to the job posting.")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        addresses = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ScrapeError(f"Couldn't find the site {parts.hostname}.") from exc
    for address in addresses:
        if not ipaddress.ip_address(address[4][0]).is_global:
            raise ScrapeError("That link points to a private network address.")


def fetch_page_text(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0"}
    for _ in range(MAX_REDIRECTS + 1):
        _check_public_url(url)
        try:
            response = requests.get(
                url, headers=headers, timeout=FETCH_TIMEOUT_SECONDS, allow_redirects=False, stream=True
            )
        except requests.RequestException as exc:
            raise ScrapeError(f"Couldn't load that page. {LOGIN_HINT}") from exc

        with response:
            if response.is_redirect and response.headers.get("location"):
                url = urljoin(url, response.headers["location"])
                continue
            if response.status_code != 200:
                raise ScrapeError(f"The page returned HTTP {response.status_code}. {LOGIN_HINT}")

            body = bytearray()
            for chunk in response.iter_content(chunk_size=65536):
                body.extend(chunk)
                if len(body) > MAX_PAGE_BYTES:
                    raise ScrapeError("That page is too large to read.")
            encoding = response.encoding or response.apparent_encoding or "utf-8"
            html = body.decode(encoding, errors="replace")
            break
    else:
        raise ScrapeError("That link redirects too many times.")

    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style", "header", "footer", "nav"]):
        element.decompose()
    text = soup.get_text(separator="\n", strip=True)
    if len(text) < MIN_JD_TEXT_CHARS:
        raise ScrapeError(f"Couldn't read a job description on that page. {LOGIN_HINT}")
    return text


def webscrap(state: ResumeState):
    try:
        return {"raw_website_text": fetch_page_text(state["jd_link"])}
    except ScrapeError as exc:
        return {"error_code": SCRAPE_FAILED, "error_message": str(exc)}


def route_after_webscrap(state: ResumeState) -> str:
    return "stop" if state.get("error_code") else "extract"
