from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

import pytest

from app.ncbi import NcbiClient
from app.orcid import OrcidClient


@pytest.mark.parametrize("service", ["ncbi", "orcid"])
def test_upstream_clients_reuse_a_connection_and_fetch_fresh_responses(service: str, monkeypatch) -> None:
    requests: list[tuple[str, int]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            requests.append(self.client_address)
            body = json.dumps({"results": [{"pmid": str(len(requests))}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/results"
        try:
            if service == "ncbi":
                ncbi = NcbiClient(timeout=3, api_key="")
                monkeypatch.setattr(ncbi, "_throttle", lambda: None)
                try:
                    assert ncbi._request(url, {}).json()["results"][0]["pmid"] == "1"
                    assert ncbi._fetch_litsense_pmids(initial_url=url, max_pages=1) == {"2"}
                    assert ncbi._request(url, {}).json()["results"][0]["pmid"] == "3"
                finally:
                    ncbi.close()
            else:
                orcid = OrcidClient(timeout=3, min_interval_seconds=0)
                try:
                    for number in range(1, 4):
                        assert orcid._request("GET", url).json()["results"][0]["pmid"] == str(number)
                finally:
                    orcid.close()
        finally:
            server.shutdown()
            thread.join()

    assert len(requests) == 3
    assert len(set(requests)) == 1
