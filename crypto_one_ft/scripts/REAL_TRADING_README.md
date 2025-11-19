# Real Trading Integration for Token Analyzer

## Overview

The Token Analyzer now supports **real trading** on Solana blockchain using Jupiter DEX aggregator. This allows you to execute actual buy and sell orders based on AI model predictions.

## ⚠️ WARNING ⚠️

**REAL TRADING INVOLVES ACTUAL FINANCIAL RISK**
- You will be using real SOL to trade
- Losses are possible and permanent
- Start with small amounts you can afford to lose
- The AI models are not perfect and can make wrong predictions
- Network fees apply to all transactions

## Prerequisites

1. **Solana Wallet**: You need a funded Solana wallet with:
   - At least 0.01 SOL for transaction fees
   - Additional SOL for trading (recommended: start with 0.1 SOL)

2. **Environment Setup**: Configure your wallet in `.env`:
   ```bash
   # For base64-encoded keypair (from Solana CLI)
   SECRET_KEY=YOUR_BASE64_ENCODED_KEYPAIR

   # OR for Phantom wallet (base58 private key)
   PHANTOM_KEY_B58=YOUR_BASE58_PRIVATE_KEY

   # Optional: Configure RPC and slippage
   RPC_URL=https://api.mainnet-beta.solana.com
   SLIPPAGE_BPS=50  # 0.5% slippage
   DEFAULT_BUY_AMOUNT_SOL=0.1  # Default buy amount
   PRIORITY_FEE=auto  # "auto" or specific amount like "20000" (0.00002 SOL)
   ```

## How to Use Real Trading

1. **Start the Token Analyzer**:
   ```bash
   python crypto_one_ft/scripts/token_analyzer_inference_server.py
   ```

2. **Select a Model**: Choose which trained model to use for predictions

3. **Choose Watch Mode**: Select option 2 for continuous monitoring

4. **Select Trading Mode**:
   - **Paper Trading (1)**: Simulated trades, no real money
   - **Real Trading (2)**: Actual blockchain transactions

5. **If Real Trading is Selected**:
   - The script will load your wallet from environment
   - Display your wallet address and SOL balance
   - Ask for buy amount per trade (default: 0.1 SOL)
   - Require confirmation before proceeding

6. **Configure Trading Parameters**:
   - **Stop Loss**: Percentage drop from highest price to trigger sell
   - **AI Sell Model**: Use advanced AI for exit timing (recommended)

## Trading Logic

### Buy Conditions
The bot will buy when ALL conditions are met:
- AI model predicts "PROFIT" with >80% confidence
- Not currently holding a position
- Sell model doesn't predict immediate sell (if enabled)

### Sell Conditions
The bot will sell when ANY condition is met:
- AI sell model signals exit (if enabled)
- Sell probability drops 8 percentage points from buy level
- Stop loss triggered (price drops X% from highest)
- Buy model confidence drops ≤80%
- Buy model prediction changes from PROFIT
- No prediction available for 10 seconds

## Real Trading Features

- **Automatic Execution**: Trades execute automatically based on AI signals
- **Jupiter Integration**: Uses Jupiter aggregator for best prices
- **Full Token Sales**: Always sells entire token balance
- **Transaction Tracking**: All trades show transaction signatures
- **Real ROI Calculation**: Based on actual SOL amounts received
- **Safety Features**:
  - Minimum hold time: 10 seconds (prevents sell loops)
  - Safe sell thresholds: 95% confidence required
  - Transaction confirmations before proceeding

## Example Session

```
[bold]Trading Mode Selection[/bold]

  1) Paper Trading (simulated)
  2) Real Trading (actual SOL)

Select trading mode: 2

⚠️  REAL TRADING MODE ⚠️
You will be using actual SOL to trade. Ensure you understand the risks.

✓ Wallet: CvgQC652...LgKK
✓ SOL Balance: 2.5432 SOL

Enter buy amount in SOL (max: 2.5432): 0.1

Confirm REAL trading with 0.1 SOL per trade? No

Starting REAL Trading Watch Mode
Token: BONK (HZ1JovNi)
Mode: REAL
Buy Amount: 0.1 SOL
Stop Loss: 5%
Sell Model: Enabled

[EXECUTING REAL BUY]: BONK with 0.1 SOL...
✅ REAL BUY EXECUTED: BONK
   Signature: 3xY9Km2n...
   Tokens received: 4532100
   Price impact: 0.12%
   View: https://solscan.io/tx/3xY9Km2n...

[EXECUTING REAL SELL]: BONK...
✅ REAL SELL EXECUTED: BONK
   Signature: 7hK3Nm9x...
   SOL received: 0.1023 SOL
   Actual ROI: +2.30%
   View: https://solscan.io/tx/7hK3Nm9x...
```

## Safety Tips

1. **Start Small**: Test with minimal amounts (0.01-0.1 SOL)
2. **Monitor Closely**: Watch the first few trades carefully
3. **Use Stop Loss**: Always enable stop loss to limit downside
4. **Check Liquidity**: Ensure tokens have sufficient liquidity
5. **Network Conditions**: High network congestion increases fees
6. **Backup Wallet**: Never share your private keys

## Troubleshooting

- **"No wallet keypair found"**: Check your .env file has SECRET_KEY or PHANTOM_KEY_B58
- **"Insufficient SOL balance"**: Add more SOL to your wallet
- **"Transaction failed"**: May be due to slippage, network issues, or insufficient liquidity
- **"Failed to get quote"**: Token might not be available on Jupiter

## Differences from Paper Trading

| Feature | Paper Trading | Real Trading |
|---------|--------------|--------------|
| Uses Real SOL | No | Yes |
| Transaction Fees | No | Yes |
| Slippage Impact | Simulated | Real |
| ROI Calculation | Estimated | Actual |
| Risk | None | Real Financial Risk |

## Support

For issues or questions:
1. Check transaction on Solscan using provided links
2. Verify wallet balance and token holdings
3. Review AI model predictions and confidence levels
4. Ensure proper environment configuration 