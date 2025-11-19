@echo off
echo Testing buy model training with fixes...

python -m crypto_one_ft.models.train_buy_shards ^
  --device cuda ^
  --features-dir E:\crypto-one\crypto_one_ft\features\sell_v89 ^
  --labels-dir E:\crypto-one\crypto_one_ft\features\buy_labels_fast2 ^
  --model-out E:\crypto-one\crypto_one_ft\models\Buy_V2\test_fixed.pt ^
  --epochs 2 ^
  --batch-size 256 ^
  --lr 0.0005 ^
  --wd 0.0001 ^
  --seq-len 64 ^
  --num-workers 0 ^
  --log-interval 10 ^
  --d-token 16 ^
  --n-layers 2 ^
  --no-amp ^
  --debug-loss ^
  --log-grad ^
  --max-grad-norm 1.0

echo Training completed!
pause