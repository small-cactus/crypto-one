# Wallet

A Python-based wallet management system for Solana blockchain interactions, featuring token swaps using Jupiter.

## Features

- Solana token swaps using Jupiter
- Detailed transaction logging
- Error handling and retry mechanisms
- Command-line interface for easy interaction

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

The main script `solana_swap.py` provides functionality for swapping tokens on Solana using Jupiter:

```bash
python solana_swap.py --rpc-url <RPC_URL> \
                     --secret-key <BASE64_ENCODED_KEYPAIR> \
                     --action <buy|sell> \
                     --token-mint <TOKEN_MINT_ADDRESS> \
                     --amount <AMOUNT_IN_LAMPORTS> \
                     --slippage-bps <SLIPPAGE_BPS>
```

### Arguments

- `--rpc-url`: Solana RPC endpoint URL (required)
- `--secret-key`: Base64-encoded Solana keypair secret (required)
- `--action`: Trade action: 'buy' (SOL→token) or 'sell' (token→SOL) (required)
- `--token-mint`: The SPL token mint address to buy or sell (required)
- `--amount`: Amount in lamports (default: 1_000_000_000)
- `--slippage-bps`: Slippage in basis points (default: 50)

## Example

```bash
python solana_swap.py \
  --rpc-url "https://api.mainnet-beta.solana.com" \
  --secret-key "YOUR_BASE64_ENCODED_KEYPAIR" \
  --action buy \
  --token-mint "YOUR_TOKEN_MINT_ADDRESS" \
  --amount 1000000000 \
  --slippage-bps 50
```

## Security

- Never share your secret key
- Always verify transaction details before confirming
- Use appropriate slippage settings to protect against price movements

## License

MIT 