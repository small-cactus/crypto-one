def test_imports():
    """Test if we can import basic modules."""
    import crypto_pipeline
    assert crypto_pipeline is not None
    
    # Test if we can access utils
    from crypto_pipeline import utils
    assert utils is not None
    
    # Test if configuration file exists
    import os
    assert os.path.exists('crypto_pipeline/config.yaml') 

def test_extract_swaps_with_string_description():
    from crypto_pipeline.utils.helpers import extract_swaps
    dummy_tx = [{
        "signature": "abc",
        "timestamp": 1710000000,
        "description": "Jupiter Swap",      # <-- string, used to blow up
        "parsedInstructions": []
    }]
    rows, sig = extract_swaps(dummy_tx, "FakeWallet11111111111111111111111111111")
    print(f"extract_swaps returned rows={rows}, sig={sig}")
    assert rows == []  # no exception; rows empty as expected

test_extract_swaps_with_string_description() 