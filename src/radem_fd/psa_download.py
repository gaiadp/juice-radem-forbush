"""Download of the ESA PSA raw RADEM files (sc + hk CDF) from the PSA HTTP archive (data/README.md).

Archive layout below the base URL: <phase>[/<sub-phase>]/<sc|hk>/<YYYYMM>/radem_raw_<kind>_<YYYYMMDD>__<v>_<r>.cdf
"""
import base64
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from .io import _PSA_NAME

_HREF = re.compile(r'href="([^"?#]+)"', re.IGNORECASE)
_MONTH = re.compile(r"^\d{6}$")
KINDS = ("sc", "hk")


USER_AGENT = "Mozilla/5.0 (compatible; radem-fd PSA downloader)"
_AUTH: dict[str, str] = {}  # HTTP Basic header, set by set_credentials (never written to disk)


def set_credentials(user: str | None, password: str | None) -> None:
    """COSMOS account for the PSA archive (HTTP Basic authentication, required since Nov 2026).

    Args:
        user, password: account; None / empty user removes the credentials.
    """
    _AUTH.clear()
    if user:
        token = base64.b64encode(f"{user}:{password or ''}".encode()).decode("ascii")
        _AUTH["Authorization"] = f"Basic {token}"


def _get(url: str, timeout: float = 60, tries: int = 4) -> bytes:
    """Body of a URL, retried on server and network errors (not on client errors)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **_AUTH})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code < 500 or i == tries - 1:  # client errors (401, 403, 404) are not retried
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if i == tries - 1:
                raise
        time.sleep(2 ** i)


def parse_listing(html: str) -> tuple[list[str], list[str]]:
    """Names in an Apache directory listing, without parent / sort links.

    Args:
        html: page of the listing.
    Returns:
        (sub-directory names, file names).
    """
    dirs, files = [], []
    for href in _HREF.findall(html):
        if href.startswith(("/", "http:", "https:", "..", "./", "mailto:")):
            continue
        name = urllib.parse.unquote(href)
        (dirs if name.endswith("/") else files).append(name.rstrip("/"))
    return dirs, files


def find_remote(base_url: str, start, end, kinds=KINDS) -> pd.DataFrame:
    """Walk the archive and keep the latest version of each (kind, day) with start <= day <= end. Only the month
    folders (YYYYMM) of the period are opened.

    Args:
        base_url: root of the archive (config psa.download_url).
        start, end: dates (inclusive).
        kinds: file kinds to look for (e.g. sc, hk).
    Returns:
        kind, day, version, phase, rel (path relative to base_url), url.
    """
    base_url = base_url.rstrip("/") + "/"
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    months = {f"{m:%Y%m}" for m in pd.date_range(start.replace(day=1), end, freq="MS")}
    rows, todo = [], [""]
    while todo:
        rel = todo.pop()
        dirs, files = parse_listing(_get(base_url + rel).decode("utf-8", "replace"))
        for d in dirs:
            if (_MONTH.match(d) and d not in months) or (d in KINDS and d not in kinds):
                continue
            todo.append(f"{rel}{d}/")
        for f in files:
            m = _PSA_NAME.search(f)
            if not m or m.group(1) not in kinds:
                continue
            day = pd.Timestamp(m.group(2))
            if start <= day <= end:
                parts = Path(rel).parts  # <phase...>/<kind>/<YYYYMM>
                rows.append({"kind": m.group(1), "day": day, "version": (int(m.group(3)), int(m.group(4))),
                             "phase": parts[-3] if len(parts) >= 3 else "unknown",
                             "rel": rel + f, "url": base_url + rel + f})
    cols = ["kind", "day", "version", "phase", "rel", "url"]
    out = pd.DataFrame(rows, columns=cols)
    if out.empty:
        return out
    out = out.sort_values(["kind", "day", "version"]).drop_duplicates(["kind", "day"], keep="last")
    return out.reset_index(drop=True)


MIN_BYTES = 1024  # a daily CDF is ~0.3-0.5 MB; anything smaller is an error


def _is_html(head: bytes) -> bool:
    """True if the downloaded bytes start like an HTML page (login or error page instead of a CDF)."""
    return head.lstrip().lower().startswith((b"<", b"<!doctype", b"<html"))


def download_file(url: str, dest: Path, timeout: float = 120) -> str:
    """Download url to dest, written via a .part file so that an interrupted download never leaves a truncated file
    with the final name. Existing valid files are skipped.

    Args:
        url: remote file; dest: local path; timeout: seconds.
    Returns:
        'skipped' or 'downloaded'.
    Raises:
        On network errors and when the server returns an error page or a tiny file.
    """
    if dest.exists() and dest.stat().st_size >= MIN_BYTES:
        with open(dest, "rb") as f:
            if not _is_html(f.read(512)):
                return "skipped"
    data = _get(url, timeout)
    if len(data) < MIN_BYTES or _is_html(data[:512]):
        raise ValueError(f"server returned an error page or a tiny file ({len(data)} bytes)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return "downloaded"


def day_ranges(days) -> list[str]:
    """Days as readable runs of consecutive days.

    Args:
        days: days (any order).
    Returns:
        'dd/mm/yyyy -> dd/mm/yyyy' strings for consecutive runs ('dd/mm/yyyy' for a single day), in time order.
    """
    out, cur = [], None
    for d in sorted(days):
        if cur and (d - cur[1]).days == 1:
            cur[1] = d
        else:
            if cur:
                out.append(cur)
            cur = [d, d]
    if cur:
        out.append(cur)
    return [f"{a:%d/%m/%Y}" if a == b else f"{a:%d/%m/%Y} -> {b:%d/%m/%Y}" for a, b in out]
