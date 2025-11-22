import trading


def test_derive_hosts_strips_paths():
    v1_hosts, v6_hosts = trading.JupiterClient._derive_hosts("https://lite-api.jup.ag/swap/v1")
    assert v1_hosts[0] == "https://lite-api.jup.ag/swap/v1"
    assert all("/v6" not in host for host in v1_hosts)
    # /v6 hosts should stay path-free so /swap/v1 is appended just once later
    assert all(not h.endswith("/swap/v1/v6") for h in v6_hosts)


def test_derive_hosts_handles_v6_input():
    v1_hosts, v6_hosts = trading.JupiterClient._derive_hosts("https://quote-api.jup.ag/v6")
    assert "https://quote-api.jup.ag/swap/v1" in v1_hosts
    assert v6_hosts[0] == "https://quote-api.jup.ag"
