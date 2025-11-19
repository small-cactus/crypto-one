#!/usr/bin/env python3
"""
Backtest Configuration for Exponential SELL Threshold Trading System

This module defines parameter grids for comprehensive backtesting of the
exponential SELL policy across different market conditions and configurations.

The grid search covers:
- Threshold parameters (p_floor, p0, p1)
- Confirmation settings (confirm_hits, ewma_alpha)
- Safety features (emergency_cutoff, threshold_margin)
"""

import itertools
from typing import Dict, List, Any


# Base configuration template
BASE_CONFIG = {
    'sell_policy': {
        'type': 'exponential_v1',
        't0_min': 10,
        't1_min': 15,
        'min_hold_hard': 0,
        'calibrator': 'none',
        'log_debug': False
    }
}

# Parameter grids for optimization
PARAMETER_GRIDS = {
    # Core threshold parameters
    'p_floor': [0.55, 0.60, 0.65],
    'p0': [0.88, 0.90, 0.92],
    'p1': [0.78, 0.80, 0.82],

    # Confirmation and smoothing
    'confirm_hits': [1, 2, 3],
    'ewma_alpha': [0.5, 0.6, 0.7],

    # Safety and fine-tuning
    'threshold_margin': [0.00, 0.02],
    'emergency_cutoff': [0.990, 0.995, 0.999],
}

# Alternative parameter sets for different market regimes
CONSERVATIVE_GRID = {
    'p_floor': [0.60, 0.65],
    'p0': [0.90, 0.92],
    'p1': [0.80, 0.82],
    'confirm_hits': [2, 3],
    'ewma_alpha': [0.5, 0.6],
    'threshold_margin': [0.02],
    'emergency_cutoff': [0.995, 0.999],
}

AGGRESSIVE_GRID = {
    'p_floor': [0.55, 0.60],
    'p0': [0.88, 0.90],
    'p1': [0.78, 0.80],
    'confirm_hits': [1, 2],
    'ewma_alpha': [0.6, 0.7],
    'threshold_margin': [0.00],
    'emergency_cutoff': [0.990, 0.995],
}

# Quick test grid for development
QUICK_TEST_GRID = {
    'p_floor': [0.60],
    'p0': [0.90],
    'p1': [0.80],
    'confirm_hits': [2],
    'ewma_alpha': [0.6],
    'threshold_margin': [0.00],
    'emergency_cutoff': [0.995],
}


def generate_config_combinations(parameter_grid: Dict[str, List]) -> List[Dict[str, Any]]:
    """
    Generate all combinations of parameters from a grid.

    Args:
        parameter_grid: Dictionary with parameter names as keys and lists of values

    Returns:
        List of configuration dictionaries
    """
    # Get parameter names and value lists
    param_names = list(parameter_grid.keys())
    param_values = list(parameter_grid.values())

    # Generate all combinations
    combinations = list(itertools.product(*param_values))

    configs = []
    for combo in combinations:
        # Create config from base template
        config = {
            'sell_policy': BASE_CONFIG['sell_policy'].copy()
        }

        # Add parameter values
        for param_name, param_value in zip(param_names, combo):
            config['sell_policy'][param_name] = param_value

        configs.append(config)

    return configs


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate that a configuration has valid parameter relationships.

    Args:
        config: Configuration dictionary

    Returns:
        True if configuration is valid, False otherwise
    """
    policy_config = config.get('sell_policy', {})

    try:
        # Check basic parameter constraints
        p0 = policy_config.get('p0', 0.90)
        p1 = policy_config.get('p1', 0.80)
        p_floor = policy_config.get('p_floor', 0.60)

        # Validate threshold relationships
        if not (p_floor < p1 < p0 <= 1.0):
            return False

        # Validate probability ranges
        if not (0.0 <= p_floor <= 1.0 and 0.0 <= p1 <= 1.0 and 0.0 <= p0 <= 1.0):
            return False

        # Validate other parameters
        confirm_hits = policy_config.get('confirm_hits', 2)
        if confirm_hits < 1 or confirm_hits > 5:
            return False

        ewma_alpha = policy_config.get('ewma_alpha', 0.6)
        if not (0.0 < ewma_alpha <= 1.0):
            return False

        emergency_cutoff = policy_config.get('emergency_cutoff', 0.995)
        if not (0.9 <= emergency_cutoff <= 1.0):
            return False

        return True

    except (KeyError, TypeError, ValueError):
        return False


def get_configuration_set(set_name: str = 'default') -> List[Dict[str, Any]]:
    """
    Get a predefined set of configurations for backtesting.

    Args:
        set_name: Name of the configuration set
                 ('default', 'conservative', 'aggressive', 'quick_test')

    Returns:
        List of valid configuration dictionaries
    """
    grid_map = {
        'default': PARAMETER_GRIDS,
        'conservative': CONSERVATIVE_GRID,
        'aggressive': AGGRESSIVE_GRID,
        'quick_test': QUICK_TEST_GRID,
    }

    if set_name not in grid_map:
        raise ValueError(f"Unknown configuration set: {set_name}")

    grid = grid_map[set_name]
    configs = generate_config_combinations(grid)

    # Filter out invalid configurations
    valid_configs = [config for config in configs if validate_config(config)]

    return valid_configs


def print_configuration_summary(configs: List[Dict[str, Any]]) -> None:
    """
    Print a summary of configuration parameters.

    Args:
        configs: List of configuration dictionaries
    """
    if not configs:
        print("No configurations provided")
        return

    print(f"Configuration Summary ({len(configs)} total configs)")
    print("=" * 50)

    # Collect parameter ranges
    param_ranges = {}
    for config in configs:
        policy_config = config['sell_policy']
        for key, value in policy_config.items():
            if key not in param_ranges:
                param_ranges[key] = set()
            param_ranges[key].add(value)

    # Print ranges
    for param, values in sorted(param_ranges.items()):
        if param in ['type', 'calibrator', 'log_debug']:
            continue
        sorted_values = sorted(values) if all(isinstance(v, (int, float)) for v in values) else list(values)
        print(f"{param:20s}: {sorted_values}")


def create_backtest_configs_file(output_path: str = 'backtest_configs.py',
                                set_name: str = 'default') -> None:
    """
    Create a Python file with all backtest configurations.

    Args:
        output_path: Path to output file
        set_name: Configuration set name
    """
    configs = get_configuration_set(set_name)

    with open(output_path, 'w') as f:
        f.write('#!/usr/bin/env python3\n')
        f.write('"""\n')
        f.write(f'Generated backtest configurations for set: {set_name}\n')
        f.write(f'Total configurations: {len(configs)}\n')
        f.write('"""\n\n')
        f.write('BACKTEST_CONFIGS = [\n')

        for i, config in enumerate(configs):
            f.write(f'    # Configuration {i+1}\n')
            f.write(f'    {repr(config)},\n\n')

        f.write(']\n')

    print(f"Created {output_path} with {len(configs)} configurations")


# Example usage and testing
if __name__ == "__main__":
    # Test different configuration sets
    for set_name in ['quick_test', 'conservative', 'aggressive', 'default']:
        print(f"\n{set_name.upper()} CONFIGURATION SET:")
        print("-" * 40)

        configs = get_configuration_set(set_name)
        print_configuration_summary(configs)

        # Show first config as example
        if configs:
            print(f"\nExample config:")
            example_config = configs[0]
            for key, value in example_config['sell_policy'].items():
                print(f"  {key}: {value}")

    # Test configuration validation
    print("\n\nTESTING CONFIGURATION VALIDATION:")
    print("-" * 40)

    valid_config = {
        'sell_policy': {
            'p0': 0.90,
            'p1': 0.80,
            'p_floor': 0.60,
            'confirm_hits': 2,
            'ewma_alpha': 0.6,
            'emergency_cutoff': 0.995
        }
    }

    invalid_config = {
        'sell_policy': {
            'p0': 0.70,  # Invalid: p0 < p1
            'p1': 0.80,
            'p_floor': 0.60,
            'confirm_hits': 2,
            'ewma_alpha': 0.6,
            'emergency_cutoff': 0.995
        }
    }

    print(f"Valid config validation: {validate_config(valid_config)}")
    print(f"Invalid config validation: {validate_config(invalid_config)}")

    # Generate sample backtest configs file
    print(f"\nGenerating sample backtest configs...")
    create_backtest_configs_file('sample_backtest_configs.py', 'quick_test')