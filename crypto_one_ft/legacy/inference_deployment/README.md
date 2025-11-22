# Crypto One FT - Inference Deployment

This is a self-contained inference deployment package for the Crypto One FT model. It includes everything needed to run model inference on a macbook with a single command.

## 🚀 Quick Start - One Command Does Everything!

```bash
# Make the script executable (only needed once)
chmod +x start.sh

# Run everything with one command
./start.sh
```

That's it! The script will automatically:
- ✅ Install Homebrew (if needed)
- ✅ Install Docker Desktop (if needed)
- ✅ Start Docker
- ✅ Build the application
- ✅ Launch the Token Analyzer

## 📋 What You Need

- **A Mac** (macOS)
- **The model files** (already included if you got this package)
- **Internet connection** (for first-time setup)

That's all! The script handles everything else.

## 🎮 Using the Token Analyzer

Once started, you'll see an interactive menu:

1. **Single Prediction**: Analyze one token
2. **Watch Mode**: Monitor a token continuously with paper trading

Just follow the on-screen prompts. It's that easy!

## 📁 What's Included

```
inference_deployment/
├── models/ft.pt           # The AI model
├── features/scalers.pkl   # Data processors
├── scripts/               # Application code
├── start.sh              # The magic script that does everything
├── stop.sh               # Stop everything
└── README.md             # This file
```

## 🛑 Stopping the Application

- **While running**: Press `Ctrl+C`
- **To clean up everything**: Run `./stop.sh`

## 🆘 Troubleshooting

### "Permission denied" when running ./start.sh
```bash
chmod +x start.sh
./start.sh
```

### The script asks for my password
This is normal when installing software. It's your Mac password.

### "Model file not found"
Make sure these files exist:
- `models/ft.pt`
- `features/scalers.pkl`

### Docker Desktop needs to be updated
Let it update, then run `./start.sh` again.

## 🔧 Advanced Usage

### Just the API Server (No UI)
```bash
docker-compose up inference
```

### API Endpoints
- Health check: `http://localhost:8000/health`
- Predictions: `http://localhost:8000/predict`
- API docs: `http://localhost:8000/docs`

### Making API Predictions
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "token_mint": "YOUR_TOKEN_ADDRESS",
    "price": 0.001234,
    "volume_m5": 50000,
    "trend5m": 0.05,
    "trend15m": 0.02,
    "rsi14": 65.5,
    "macd_fast": 0.002,
    "macd_slow": 0.001,
    "macd_hist": 0.001,
    "buys_per_min": 12.5,
    "buyer_sell_gap": 0.3,
    "liquidity": 100000,
    "buyers_total": 150,
    "sellers_total": 50,
    "age_min": 60,
    "buyers_total_log": 5.01,
    "pair_age_log": 4.09,
    "sellers_total_log": 3.91
  }'
```

## 📦 Moving to Another Mac

1. Copy this entire folder to the new Mac
2. Run `./start.sh`
3. That's it!

## 📊 Model Information

The model predicts three classes for crypto tokens:
- **Loss**: Likely to decrease in value
- **Neutral**: Likely to stay stable
- **Profit**: Likely to increase in value

It uses 17 different features from DexScreener data to make predictions.

---

**Need help?** The application is designed to be self-explanatory. Just run `./start.sh` and follow the prompts! 