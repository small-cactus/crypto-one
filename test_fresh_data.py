#!/usr/bin/env python3
"""
Fresh Data Testing Script

Tests the ML model with fresh data pulled from Helius API to evaluate:
- Out-of-sample performance
- Real-world applicability  
- Data distribution drift
- Model robustness
"""

import os
import sys
import asyncio
import logging
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Data processing imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Configuration imports
from dotenv import load_dotenv
import yaml

# Import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from token_investment_analyzer import TokenInvestmentAnalyzer
from scripts.inference import ModelInference

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FreshDataTester:
    """
    Class for testing model performance on fresh data from Helius.
    """
    
    def __init__(self):
        """Initialize the fresh data tester."""
        logger.info("Initializing Fresh Data Tester...")
        
        # Load configuration
        load_dotenv()
        with open('config.yaml', 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize components
        self.token_analyzer = TokenInvestmentAnalyzer()
        self.model_inference = ModelInference()
        
        # Results storage
        self.test_results = []
        self.summary_stats = {}
        
        logger.info("Fresh Data Tester initialized")
    
    async def fetch_random_tokens_from_db(self, limit: int = 20) -> list:
        """Fetch random token mints from the database for testing."""
        logger.info(f"Fetching {limit} random tokens from database...")
        
        try:
            # Connect to database using token analyzer's connection
            await self.token_analyzer.ensure_session()
            
            # For now, use a mix of known tokens and some from our data
            known_tokens = [
                "So11111111111111111111111111111111111111112",  # WSOL
                "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",  # USDC
                "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",  # USDT
                "7vfCXTUXx5WJV5JADk17DUJ4ksgau7utNKj4b963voxs",  # ETH
                "mSoLzYCxHdYgdzU16g5QSh3i5K3z3KZK7ytfqcJm7So",   # mSOL
            ]
            
            # TODO: Query database for more tokens
            # For now, return the known tokens
            test_tokens = known_tokens[:limit]
            
            logger.info(f"Selected {len(test_tokens)} tokens for testing")
            return test_tokens
            
        except Exception as e:
            logger.error(f"Failed to fetch tokens: {e}")
            return []
    
    async def test_token_prediction(self, token_mint: str) -> dict:
        """Test prediction for a single token."""
        logger.info(f"Testing token: {token_mint[:8]}...")
        
        test_result = {
            'token_mint': token_mint,
            'timestamp': datetime.now().isoformat(),
            'success': False,
            'error': None
        }
        
        try:
            # Get current price
            price_result = await self.token_analyzer.get_current_price(token_mint)
            if not price_result:
                test_result['error'] = 'No price data available'
                return test_result
            
            current_price, swap_data = price_result
            test_result['current_price'] = current_price
            
            # Get comprehensive token history
            swaps = await self.token_analyzer.fetch_comprehensive_token_history(
                token_mint, hours=24
            )
            test_result['num_swaps'] = len(swaps)
            
            if len(swaps) < 5:
                test_result['error'] = f'Insufficient swap data ({len(swaps)} swaps)'
                return test_result
            
            # Test ML prediction
            confidence, prediction_details = await self.token_analyzer.get_investment_confidence(
                token_mint, show_details=False
            )
            
            test_result['confidence'] = confidence
            test_result['prediction_details'] = prediction_details
            test_result['ml_used'] = prediction_details.get('ml_based_decision', False)
            
            if test_result['ml_used']:
                test_result['features_count'] = prediction_details.get('features_count', 0)
                test_result['model_prediction'] = prediction_details.get('model_prediction', {})
            else:
                test_result['fallback_reason'] = prediction_details.get('reason', 'Unknown')
            
            # Analyze data quality
            test_result['data_quality'] = self._assess_data_quality(swaps)
            
            # Calculate price features to compare with training data
            test_result['price_features'] = await self._calculate_price_features(
                token_mint, current_price, swaps
            )
            
            test_result['success'] = True
            
            logger.info(f"  Price: {current_price:.8f} SOL")
            logger.info(f"  Confidence: {confidence:.2%}")
            logger.info(f"  ML Used: {test_result['ml_used']}")
            logger.info(f"  Swaps: {len(swaps)}")
            
        except Exception as e:
            logger.error(f"Error testing token {token_mint[:8]}: {e}")
            test_result['error'] = str(e)
        
        return test_result
    
    def _assess_data_quality(self, swaps: list) -> dict:
        """Assess the quality of swap data."""
        if not swaps:
            return {'quality_score': 0.0, 'issues': ['No data']}
        
        df = pd.DataFrame(swaps)
        issues = []
        quality_score = 1.0
        
        # Check time span
        if 'block_time' in df.columns:
            time_span = (df['block_time'].max() - df['block_time'].min()).total_seconds() / 3600
            if time_span < 1:
                issues.append('Insufficient time span (<1 hour)')
                quality_score -= 0.3
        else:
            issues.append('No timestamp data')
            quality_score -= 0.4
        
        # Check price data
        if 'price_sol' not in df.columns:
            issues.append('No price data')
            quality_score -= 0.5
        elif df['price_sol'].isnull().any():
            issues.append('Missing price values')
            quality_score -= 0.3
        
        # Check for price volatility
        if 'price_sol' in df.columns and len(df) > 1:
            price_cv = df['price_sol'].std() / df['price_sol'].mean()
            if price_cv < 0.01:
                issues.append('Low price volatility')
                quality_score -= 0.2
        
        # Check swap count
        if len(swaps) < 10:
            issues.append('Low swap count')
            quality_score -= 0.2
        
        return {
            'quality_score': max(0.0, quality_score),
            'issues': issues,
            'swap_count': len(swaps),
            'time_span_hours': time_span if 'block_time' in df.columns else 0
        }
    
    async def _calculate_price_features(self, token_mint: str, current_price: float, swaps: list) -> dict:
        """Calculate price features for comparison with training data."""
        try:
            # Convert swaps to DataFrame
            df = pd.DataFrame(swaps)
            
            if 'price_sol' not in df.columns or 'block_time' not in df.columns:
                return {'error': 'Missing required columns'}
            
            # Sort by time
            df = df.sort_values('block_time')
            current_time = datetime.now()
            
            features = {}
            
            # Calculate price changes for different windows
            for window_hours in [1, 6, 24]:
                window_start = current_time - timedelta(hours=window_hours)
                
                # Get prices in window
                window_data = df[df['block_time'] >= window_start]
                
                if len(window_data) >= 2:
                    start_price = window_data.iloc[0]['price_sol']
                    end_price = window_data.iloc[-1]['price_sol']
                    
                    if start_price > 0:
                        price_change = ((end_price - start_price) / start_price) * 100
                        features[f'price_change_{window_hours}h'] = price_change
                    
                    # Volatility
                    features[f'volatility_{window_hours}h'] = window_data['price_sol'].std()
                else:
                    features[f'price_change_{window_hours}h'] = np.nan
                    features[f'volatility_{window_hours}h'] = np.nan
            
            # Current price info
            features['current_price'] = current_price
            features['price_range_24h'] = df['price_sol'].max() - df['price_sol'].min()
            features['avg_price_24h'] = df['price_sol'].mean()
            
            return features
            
        except Exception as e:
            return {'error': str(e)}
    
    async def run_fresh_data_tests(self, num_tokens: int = 10):
        """Run fresh data tests on multiple tokens."""
        logger.info(f"Starting fresh data tests on {num_tokens} tokens...")
        
        try:
            # Load model first
            await self.model_inference.load_model()
            
            # Get test tokens
            test_tokens = await self.fetch_random_tokens_from_db(num_tokens)
            
            if not test_tokens:
                logger.error("No test tokens available")
                return
            
            # Test each token
            for i, token_mint in enumerate(test_tokens, 1):
                logger.info(f"\n--- Testing token {i}/{len(test_tokens)} ---")
                
                result = await self.test_token_prediction(token_mint)
                self.test_results.append(result)
                
                # Add small delay to avoid rate limiting
                await asyncio.sleep(1)
            
            # Analyze results
            self._analyze_test_results()
            
            # Save results
            self._save_test_results()
            
            logger.info(f"\nFresh data testing complete! Tested {len(self.test_results)} tokens")
            
        except Exception as e:
            logger.error(f"Fresh data testing failed: {e}")
            raise
        finally:
            await self.token_analyzer.cleanup()
    
    def _analyze_test_results(self):
        """Analyze the test results."""
        logger.info("Analyzing test results...")
        
        if not self.test_results:
            logger.warning("No test results to analyze")
            return
        
        # Basic statistics
        total_tests = len(self.test_results)
        successful_tests = len([r for r in self.test_results if r['success']])
        ml_used_count = len([r for r in self.test_results if r.get('ml_used', False)])
        
        self.summary_stats = {
            'total_tests': total_tests,
            'successful_tests': successful_tests,
            'success_rate': successful_tests / total_tests,
            'ml_usage_rate': ml_used_count / total_tests,
            'ml_used_count': ml_used_count,
            'fallback_count': total_tests - ml_used_count
        }
        
        # Analyze successful tests
        successful_results = [r for r in self.test_results if r['success']]
        
        if successful_results:
            # Confidence statistics
            confidences = [r['confidence'] for r in successful_results]
            self.summary_stats['confidence_stats'] = {
                'mean': np.mean(confidences),
                'std': np.std(confidences),
                'min': np.min(confidences),
                'max': np.max(confidences),
                'high_confidence_count': sum(1 for c in confidences if c > 0.7),
                'low_confidence_count': sum(1 for c in confidences if c < 0.3)
            }
            
            # Data quality statistics
            quality_scores = [r['data_quality']['quality_score'] for r in successful_results]
            self.summary_stats['data_quality_stats'] = {
                'mean': np.mean(quality_scores),
                'std': np.std(quality_scores),
                'poor_quality_count': sum(1 for q in quality_scores if q < 0.5),
                'good_quality_count': sum(1 for q in quality_scores if q > 0.8)
            }
            
            # Price feature statistics (for comparison with training data)
            price_features = []
            for r in successful_results:
                if 'price_features' in r and 'error' not in r['price_features']:
                    price_features.append(r['price_features'])
            
            if price_features:
                # Analyze price change distributions
                price_changes_1h = [pf.get('price_change_1h', np.nan) for pf in price_features]
                price_changes_24h = [pf.get('price_change_24h', np.nan) for pf in price_features]
                
                # Remove NaN values
                price_changes_1h = [p for p in price_changes_1h if not np.isnan(p)]
                price_changes_24h = [p for p in price_changes_24h if not np.isnan(p)]
                
                if price_changes_1h:
                    self.summary_stats['price_change_1h_stats'] = {
                        'mean': np.mean(price_changes_1h),
                        'std': np.std(price_changes_1h),
                        'extreme_count': sum(1 for p in price_changes_1h if abs(p) > 50)
                    }
                
                if price_changes_24h:
                    self.summary_stats['price_change_24h_stats'] = {
                        'mean': np.mean(price_changes_24h),
                        'std': np.std(price_changes_24h),
                        'extreme_count': sum(1 for p in price_changes_24h if abs(p) > 100)
                    }
        
        # Analyze failures
        failed_results = [r for r in self.test_results if not r['success']]
        if failed_results:
            # Count failure reasons
            failure_reasons = {}
            for r in failed_results:
                reason = r.get('error', 'Unknown')
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            
            self.summary_stats['failure_reasons'] = failure_reasons
        
        # Analyze fallback reasons for non-ML predictions
        fallback_results = [r for r in self.test_results if r.get('success') and not r.get('ml_used')]
        if fallback_results:
            fallback_reasons = {}
            for r in fallback_results:
                reason = r.get('fallback_reason', 'Unknown')
                fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1
            
            self.summary_stats['fallback_reasons'] = fallback_reasons
    
    def _save_test_results(self):
        """Save test results to files."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save detailed results
        results_df = pd.DataFrame(self.test_results)
        results_path = f'fresh_data_test_results_{timestamp}.csv'
        results_df.to_csv(results_path, index=False)
        logger.info(f"Detailed results saved to: {results_path}")
        
        # Save summary statistics
        import json
        summary_path = f'fresh_data_test_summary_{timestamp}.json'
        with open(summary_path, 'w') as f:
            json.dump(self.summary_stats, f, indent=2, default=str)
        logger.info(f"Summary statistics saved to: {summary_path}")
    
    def print_summary(self):
        """Print a summary of test results."""
        if not self.summary_stats:
            logger.warning("No summary statistics available")
            return
        
        print("\n" + "="*60)
        print("FRESH DATA TEST SUMMARY")
        print("="*60)
        
        # Basic stats
        print(f"Total Tests: {self.summary_stats['total_tests']}")
        print(f"Successful Tests: {self.summary_stats['successful_tests']} ({self.summary_stats['success_rate']:.1%})")
        print(f"ML Usage Rate: {self.summary_stats['ml_usage_rate']:.1%}")
        
        # Confidence stats
        if 'confidence_stats' in self.summary_stats:
            conf_stats = self.summary_stats['confidence_stats']
            print(f"\nConfidence Statistics:")
            print(f"  Average: {conf_stats['mean']:.2%}")
            print(f"  Range: {conf_stats['min']:.2%} - {conf_stats['max']:.2%}")
            print(f"  High confidence (>70%): {conf_stats['high_confidence_count']}")
            print(f"  Low confidence (<30%): {conf_stats['low_confidence_count']}")
        
        # Data quality stats
        if 'data_quality_stats' in self.summary_stats:
            quality_stats = self.summary_stats['data_quality_stats']
            print(f"\nData Quality Statistics:")
            print(f"  Average Quality: {quality_stats['mean']:.2f}")
            print(f"  Poor Quality (<0.5): {quality_stats['poor_quality_count']}")
            print(f"  Good Quality (>0.8): {quality_stats['good_quality_count']}")
        
        # Price change analysis
        if 'price_change_1h_stats' in self.summary_stats:
            pc_stats = self.summary_stats['price_change_1h_stats']
            print(f"\nPrice Change (1h) Statistics:")
            print(f"  Average: {pc_stats['mean']:.2f}%")
            print(f"  Volatility: {pc_stats['std']:.2f}%")
            print(f"  Extreme moves (>50%): {pc_stats['extreme_count']}")
        
        # Failure analysis
        if 'failure_reasons' in self.summary_stats:
            print(f"\nFailure Reasons:")
            for reason, count in self.summary_stats['failure_reasons'].items():
                print(f"  {reason}: {count}")
        
        # Fallback analysis
        if 'fallback_reasons' in self.summary_stats:
            print(f"\nFallback Reasons (when ML not used):")
            for reason, count in self.summary_stats['fallback_reasons'].items():
                print(f"  {reason}: {count}")
        
        # Recommendations
        print(f"\n💡 RECOMMENDATIONS:")
        
        if self.summary_stats['ml_usage_rate'] < 0.5:
            print("  ❌ LOW ML USAGE RATE - Model rarely used on fresh data")
            print("     → Check data pipeline robustness")
            print("     → Review feature engineering for real-time data")
        
        if 'data_quality_stats' in self.summary_stats:
            if self.summary_stats['data_quality_stats']['mean'] < 0.6:
                print("  ❌ POOR DATA QUALITY - Fresh data quality is low")
                print("     → Improve data collection and validation")
        
        if 'confidence_stats' in self.summary_stats:
            if self.summary_stats['confidence_stats']['mean'] < 0.5:
                print("  ❌ LOW CONFIDENCE - Model not confident in predictions")
                print("     → Model may be overfitted to training data")
                print("     → Consider retraining with more diverse data")


async def main():
    """Main entry point."""
    try:
        tester = FreshDataTester()
        
        # Run tests on 10 tokens
        await tester.run_fresh_data_tests(num_tokens=10)
        
        # Print summary
        tester.print_summary()
        
    except Exception as e:
        logger.error(f"Fresh data testing failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    asyncio.run(main()) 