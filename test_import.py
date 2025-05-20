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