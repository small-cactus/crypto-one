#!/usr/bin/env python3
"""
Quick test to verify different configurations work
"""

def test_config_differences():
    """Test that different configs have different parameters"""
    from augmentation_config import AugmentationConfig, ConservativeConfig, AggressiveConfig
    
    print("🔧 Testing Configuration Differences...")
    
    # Check if configs are actually different
    default_factor = AugmentationConfig.AUGMENTATION_FACTOR
    conservative_factor = ConservativeConfig.AUGMENTATION_FACTOR  
    aggressive_factor = AggressiveConfig.AUGMENTATION_FACTOR
    
    print(f"Default factor: {default_factor}")
    print(f"Conservative factor: {conservative_factor}")
    print(f"Aggressive factor: {aggressive_factor}")
    
    # Check ratios
    default_pos = AugmentationConfig.TARGET_POSITIVE_RATIO
    conservative_pos = ConservativeConfig.TARGET_POSITIVE_RATIO
    aggressive_pos = AggressiveConfig.TARGET_POSITIVE_RATIO
    
    print(f"Default pos ratio: {default_pos}")
    print(f"Conservative pos ratio: {conservative_pos}")
    print(f"Aggressive pos ratio: {aggressive_pos}")
    
    # Check if they're different
    factors_different = len(set([default_factor, conservative_factor, aggressive_factor])) > 1
    ratios_different = len(set([default_pos, conservative_pos, aggressive_pos])) > 1
    
    if factors_different and ratios_different:
        print("✅ Configurations are different - system working correctly")
        return True
    else:
        print("❌ Configurations are not different enough")
        return False

def show_expected_results():
    """Show what we expect from each config"""
    from augmentation_config import AugmentationConfig, ConservativeConfig, AggressiveConfig
    
    original_size = 6545  # Known from our data
    original_positive = 138  # Known positive examples
    
    configs = [
        ("Default", AugmentationConfig),
        ("Conservative", ConservativeConfig),
        ("Aggressive", AggressiveConfig)
    ]
    
    print("\n📊 Expected Results for Each Config:")
    for name, config in configs:
        target_size = int(original_size * config.AUGMENTATION_FACTOR)
        target_positive = int(target_size * config.TARGET_POSITIVE_RATIO)
        
        print(f"\n{name} Config:")
        print(f"  Dataset: {original_size} -> {target_size} ({config.AUGMENTATION_FACTOR}x)")
        print(f"  Positive: {original_positive} -> {target_positive} ({config.TARGET_POSITIVE_RATIO*100:.0f}%)")
        print(f"  Augmentation levels: {len(config.POSITIVE_AUGMENT_LEVELS)} pos, {len(config.NEGATIVE_AUGMENT_LEVELS)} neg")

if __name__ == "__main__":
    print("🚀 Quick Configuration Test")
    print("=" * 40)
    
    success = test_config_differences()
    show_expected_results()
    
    if success:
        print("\n✅ Configuration system working!")
    else:
        print("\n❌ Configuration system needs fixes")