"""Resume the existing SEU benchmark with resilient HTTP range downloads.
Place alongside the ORIGINAL evaluate_external_seu.py. Do not edit that file:
its SHA-256 is part of the existing preparation protocol. All CLI options pass
through unchanged. No model or dataset selection changes.
"""
import argparse
import http.client
import socket
import time
from urllib.error import HTTPError, URLError
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from audit_external_ddl_v3 import RangeZIP

RETRYABLE = {408, 429, 500, 502, 503, 504}
MIN_RANGE = 256 * 1024


def retry_after(error):
    value = getattr(error, 'headers', {}).get('Retry-After') if getattr(error, 'headers', None) else None
    if not value:
        return 0
    try:
        return max(0, float(value))
    except ValueError:
        try:
            return max(0, (parsedate_to_datetime(value)-datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 0


class ResilientRangeZIP(RangeZIP):
    """Keep the original reader's strict Content-Range and ETag checks."""
    def fetch(self, start, end):
        width = end-start+1
        attempts = 3 if width > MIN_RANGE else 5
        for i in range(attempts):
            try:
                return super().fetch(start, end)
            except HTTPError as exc:
                if exc.code not in RETRYABLE:
                    raise
                delay = retry_after(exc)
                status = exc.code
                exc.close()
                last = exc
            except (URLError, TimeoutError, ConnectionError, http.client.IncompleteRead, socket.timeout) as exc:
                delay = 0
                status = 'connection error'
                last = exc
            except ValueError as exc:
                # Never retry archive mutation, mismatched ranges or full-file responses.
                if str(exc) != 'Truncated or oversized range':
                    raise
                delay = 0
                status = 'incomplete range'
                last = exc
            if i+1 < attempts:
                pause = max(delay, min(30, 2**(i+1)))
                # Respect long server-requested pauses without silently hanging.
                if pause > 120:
                    raise RuntimeError(f'Server requested a {pause:.0f}s pause; rerun later. Cache preserved.') from last
                print(f'HTTP range {start}-{end}: {status}; retry {i+2}/{attempts} in {pause:.0f}s', flush=True)
                time.sleep(pause)
        # Avoid multiplying requests when explicitly rate-limited.
        if width > MIN_RANGE and status != 429:
            mid = start + width//2 - 1
            print(f'Range {start}-{end} still failing; splitting into smaller requests.', flush=True)
            a,n = self.fetch(start,mid)
            b,m = self.fetch(mid+1,end)
            if n != m or len(a)+len(b) != width:
                raise ValueError('Split range archive size mismatch')
            return a+b,n
        raise RuntimeError(f'Range {start}-{end} failed after {attempts} attempts. Verified recording cache preserved; rerun this script.') from last


def main():
    import audit_external_seu as audit
    import evaluate_external_seu as benchmark
    if Path.cwd().resolve() != Path(__file__).resolve().parent:
        raise SystemExit('Run from your repository root.')
    # Patch only this process, leaving the original scripts and protocol untouched.
    audit.RangeZIP = ResilientRangeZIP
    print('SEU resilient transport enabled; original benchmark and selection unchanged.', flush=True)
    benchmark.main()


if __name__ == '__main__':
    main()
