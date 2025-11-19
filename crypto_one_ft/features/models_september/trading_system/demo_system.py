#!/usr/bin/env python3
"""
Demo Script for Live Trading System

Demonstrates the exponential SELL threshold policy in action with simulated data.
Shows how BUY uses fixed threshold while SELL uses time-dependent exponential decay.
"""

import numpy as np
import matplotlib.pyplot as plt
import time
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

# Import components
from sell_policy import SellPolicy, SellScheduleExp


def demo_exponential_threshold():
    """Demonstrate the exponential threshold decay"""
    print("=" * 60)
    print("EXPONENTIAL SELL THRESHOLD DEMONSTRATION")
    print("=" * 60)

    # Create schedule with exact parameters from spec
    schedule = SellScheduleExp(
        t0_min=10,    # 90% confidence required at 10 minutes
        p0=0.90,      # 90% threshold at anchor point
        t1_min=15,    # 80% confidence required at 15 minutes
        p1=0.80,      # 80% threshold at second anchor
        p_floor=0.60  # 60% asymptotic floor
    )

    print(f"Configuration:")
    print(f"  Anchor 1: {schedule.p0:.1%} confidence required at {schedule.t0_min} minutes")
    print(f"  Anchor 2: {schedule.p1:.1%} confidence required at {schedule.t1_min} minutes")
    print(f"  Floor: {schedule.p_floor:.1%} confidence (asymptotic)")
    print(f"  Calculated tau: {schedule.tau:.2f} minutes")
    print()

    # Calculate thresholds over time
    time_points = np.arange(0, 60, 1)
    thresholds = [schedule.threshold(t) for t in time_points]

    # Display key points
    print("Threshold Timeline:")
    key_times = [5, 10, 15, 20, 25, 30, 45, 60]
    for t in key_times:
        threshold = schedule.threshold(t)
        print(f"  t={t:2d} minutes: {threshold:.1%} confidence required")

    # Create visualization
    plt.figure(figsize=(12, 8))

    # Main threshold plot
    plt.subplot(2, 2, 1)
    plt.plot(time_points, np.array(thresholds) * 100, 'b-', linewidth=2, label='SELL Threshold')
    plt.axhline(y=90, color='r', linestyle='--', alpha=0.7, label='Anchor 1 (90%)')
    plt.axhline(y=80, color='orange', linestyle='--', alpha=0.7, label='Anchor 2 (80%)')
    plt.axhline(y=60, color='g', linestyle='--', alpha=0.7, label='Floor (60%)')
    plt.axvline(x=10, color='r', linestyle=':', alpha=0.7)
    plt.axvline(x=15, color='orange', linestyle=':', alpha=0.7)
    plt.xlabel('Time Since Entry (minutes)')
    plt.ylabel('Required SELL Confidence (%)')
    plt.title('Exponential SELL Threshold Decay')
    plt.legend()
    plt.grid(True, alpha=0.3)

    return schedule, time_points, thresholds


def demo_trading_scenarios():
    """Demonstrate different trading scenarios"""
    print("\n" + "=" * 60)
    print("TRADING SCENARIOS DEMONSTRATION")
    print("=" * 60)

    config = {
        'sell_policy': {
            'type': 'exponential_v1',
            't0_min': 10,
            'p0': 0.90,
            't1_min': 15,
            'p1': 0.80,
            'p_floor': 0.60,
            'emergency_cutoff': 0.995,
            'confirm_hits': 2,
            'ewma_alpha': 0.6,
            'threshold_margin': 0.00,
            'log_debug': True
        }
    }

    policy = SellPolicy(config)

    scenarios = [
        {
            'name': 'Quick Profitable Exit',
            'position_id': 'SCENARIO_1',
            'entry_minute': 1000,
            'confidence_sequence': [
                (1012, 0.85),  # t=12min, below threshold
                (1016, 0.92),  # t=16min, above threshold
                (1017, 0.93),  # t=17min, confirmed exit
            ]
        },
        {
            'name': 'Emergency Exit',
            'position_id': 'SCENARIO_2',
            'entry_minute': 2000,
            'confidence_sequence': [
                (2005, 0.75),   # t=5min, normal
                (2008, 0.996),  # t=8min, emergency!
            ]
        },
        {
            'name': 'Long Hold - Eventually Exit',
            'position_id': 'SCENARIO_3',
            'entry_minute': 3000,
            'confidence_sequence': [
                (3010, 0.85),  # t=10min, below 90%
                (3015, 0.75),  # t=15min, below 80%
                (3025, 0.70),  # t=25min, still below
                (3040, 0.65),  # t=40min, above 60% floor
                (3041, 0.65),  # t=41min, confirmed
            ]
        }
    ]

    for scenario in scenarios:
        print(f"\nScenario: {scenario['name']}")
        print("-" * 40)

        position_id = scenario['position_id']
        entry_minute = scenario['entry_minute']

        # Start position
        policy.start_trade(position_id, entry_minute)

        for minute, confidence in scenario['confidence_sequence']:
            t_since_entry = minute - entry_minute
            result = policy.decide(position_id, minute, confidence)

            threshold = result['metadata']['base_threshold']
            decision = result['decision']
            reason = result['reason']

            print(f"  t={t_since_entry:2d}min: confidence={confidence:.1%}, "
                  f"threshold={threshold:.1%} → {decision.upper()} ({reason})")

            if decision == 'exit':
                policy.close_position(position_id)
                break

    return policy


def demo_comparison_with_fixed_threshold():
    """Compare exponential policy with fixed threshold"""
    print("\n" + "=" * 60)
    print("COMPARISON: EXPONENTIAL vs FIXED THRESHOLD")
    print("=" * 60)

    # Fixed threshold at 75% (typical BUY threshold)
    fixed_threshold = 0.75

    schedule = SellScheduleExp()

    print(f"Comparing exponential policy vs fixed {fixed_threshold:.0%} threshold")
    print()

    # Simulate different confidence scenarios
    scenarios = [
        ("Moderate confidence", 0.80),
        ("High confidence", 0.85),
        ("Very high confidence", 0.90),
    ]

    for scenario_name, confidence in scenarios:
        print(f"{scenario_name} ({confidence:.0%}):")

        for t in [5, 10, 15, 20, 30, 45]:
            exp_threshold = schedule.threshold(t)

            # Decisions
            exp_decision = "EXIT" if confidence >= exp_threshold else "HOLD"
            fixed_decision = "EXIT" if confidence >= fixed_threshold else "HOLD"

            print(f"  t={t:2d}min: exponential={exp_decision} ({exp_threshold:.0%}) "
                  f"vs fixed={fixed_decision} ({fixed_threshold:.0%})")

        print()


def demo_mathematical_verification():
    """Verify the mathematical formula is implemented correctly"""
    print("\n" + "=" * 60)
    print("MATHEMATICAL FORMULA VERIFICATION")
    print("=" * 60)

    schedule = SellScheduleExp(
        t0_min=10,
        p0=0.90,
        t1_min=15,
        p1=0.80,
        p_floor=0.60
    )

    print(f"Formula: threshold(t) = p_floor + (p0 - p_floor) * exp(-max(0, t-t0) / tau)")
    print(f"Where tau = -(t1-t0) / ln((p1-p_floor)/(p0-p_floor))")
    print()

    # Manual calculation
    import math

    tau_manual = -(15-10) / math.log((0.80-0.60)/(0.90-0.60))
    print(f"Manual tau calculation: {tau_manual:.6f}")
    print(f"Schedule tau:          {schedule.tau:.6f}")
    print(f"Difference:            {abs(tau_manual - schedule.tau):.8f}")
    print()

    # Test at specific points
    test_points = [10, 12, 15, 18, 20, 25, 30]
    print("Manual vs Implementation:")
    for t in test_points:
        if t <= 10:
            manual = 0.90
        else:
            manual = 0.60 + (0.90 - 0.60) * math.exp(-(t - 10) / tau_manual)

        implementation = schedule.threshold(t)

        print(f"  t={t:2d}: manual={manual:.4f}, impl={implementation:.4f}, "
              f"diff={abs(manual - implementation):.6f}")


def create_comprehensive_visualization():
    """Create comprehensive visualization of the system"""
    schedule = SellScheduleExp()

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Threshold decay over time
    t = np.linspace(0, 60, 300)
    thresholds = [schedule.threshold(time_pt) * 100 for time_pt in t]

    ax1.plot(t, thresholds, 'b-', linewidth=2, label='Exponential Threshold')
    ax1.axhline(y=75, color='r', linestyle='--', linewidth=2, label='Fixed BUY Threshold (75%)')
    ax1.axhline(y=90, color='orange', linestyle=':', alpha=0.7, label='t0 anchor (90%)')
    ax1.axhline(y=80, color='green', linestyle=':', alpha=0.7, label='t1 anchor (80%)')
    ax1.axhline(y=60, color='purple', linestyle=':', alpha=0.7, label='Floor (60%)')
    ax1.axvline(x=10, color='orange', linestyle=':', alpha=0.5)
    ax1.axvline(x=15, color='green', linestyle=':', alpha=0.5)
    ax1.set_xlabel('Time Since Entry (minutes)')
    ax1.set_ylabel('Required Confidence (%)')
    ax1.set_title('SELL Threshold vs BUY Threshold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(50, 100)

    # 2. Decision regions
    confidence_levels = np.linspace(50, 100, 50)
    time_grid, conf_grid = np.meshgrid(t, confidence_levels)

    # Calculate decision for each point
    decisions = np.zeros_like(time_grid)
    for i, time_pt in enumerate(t):
        threshold = schedule.threshold(time_pt) * 100
        decisions[:, i] = conf_grid[:, i] >= threshold

    ax2.contourf(time_grid, conf_grid, decisions, levels=[0, 0.5, 1],
                colors=['lightcoral', 'lightgreen'], alpha=0.7)
    ax2.plot(t, thresholds, 'b-', linewidth=3, label='Threshold')
    ax2.set_xlabel('Time Since Entry (minutes)')
    ax2.set_ylabel('Model Confidence (%)')
    ax2.set_title('Decision Regions (Red=HOLD, Green=SELL)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Comparison scenarios
    times = np.arange(5, 46, 5)
    exp_thresholds = [schedule.threshold(t) * 100 for t in times]
    fixed_75 = [75] * len(times)
    fixed_80 = [80] * len(times)

    ax3.plot(times, exp_thresholds, 'bo-', linewidth=2, label='Exponential Policy')
    ax3.plot(times, fixed_75, 'r--', linewidth=2, label='Fixed 75%')
    ax3.plot(times, fixed_80, 'g--', linewidth=2, label='Fixed 80%')
    ax3.set_xlabel('Time Since Entry (minutes)')
    ax3.set_ylabel('Required Confidence (%)')
    ax3.set_title('Policy Comparison')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Time to exit for different confidence levels
    confidence_scenarios = [70, 75, 80, 85, 90, 95]
    colors = plt.cm.viridis(np.linspace(0, 1, len(confidence_scenarios)))

    for conf, color in zip(confidence_scenarios, colors):
        exit_times = []
        for t_pt in t:
            if schedule.threshold(t_pt) * 100 <= conf:
                exit_times.append(t_pt)

        if exit_times:
            first_exit = min(exit_times)
            ax4.axvline(x=first_exit, color=color, alpha=0.7,
                       label=f'{conf}% confidence')

    ax4.plot(t, thresholds, 'k-', linewidth=2, label='Threshold')
    ax4.set_xlabel('Time Since Entry (minutes)')
    ax4.set_ylabel('Required Confidence (%)')
    ax4.set_title('Exit Times by Confidence Level')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('exponential_sell_policy_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("Comprehensive visualization saved as 'exponential_sell_policy_analysis.png'")


def main():
    """Run all demonstrations"""
    print("🚀 LIVE TRADING SYSTEM - EXPONENTIAL SELL POLICY DEMO")
    print("=" * 70)

    # 1. Basic threshold demonstration
    demo_exponential_threshold()

    # 2. Trading scenarios
    demo_trading_scenarios()

    # 3. Comparison with fixed threshold
    demo_comparison_with_fixed_threshold()

    # 4. Mathematical verification
    demo_mathematical_verification()

    # 5. Create visualizations
    print("\n" + "=" * 60)
    print("CREATING VISUALIZATIONS...")
    print("=" * 60)

    try:
        create_comprehensive_visualization()
    except ImportError:
        print("Matplotlib not available, skipping visualizations")

    print("\n" + "=" * 70)
    print("🎯 DEMO COMPLETE!")
    print("=" * 70)
    print("\nKey Takeaways:")
    print("• BUY decisions use FIXED threshold (75% confidence)")
    print("• SELL decisions use EXPONENTIAL threshold that relaxes over time")
    print("• At 10 minutes: 90% confidence required to exit")
    print("• At 15 minutes: 80% confidence required to exit")
    print("• Asymptotically approaches 60% confidence floor")
    print("• Emergency exit at 99.5% confidence (immediate)")
    print("• Confirmation required (2 consecutive signals)")
    print("• EWMA smoothing reduces noise")
    print("\nThis prevents premature exits while allowing emergency stops!")


if __name__ == "__main__":
    main()