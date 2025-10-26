Bundle contents:
- moe_peakprice_seed*.pt, *_ts.pt, *.onnx (if export ok), *.config.json
- inference_helper.py

Usage:
from inference_helper import load_model, predict_peak_price
model, cfg = load_model("moe_peakprice_seed*.pt", "moe_peakprice_seed*.config.json")
# Build Xw with your week-1 feature pipeline: shape (1, T, F), feature order = cfg['feature_order']
res = predict_peak_price(model, Xw, ipo_price=46.00)
print(res)  # {'peak_price_pred': ..., 'peak_pct_pred': ..., 'p_type1': ..., 'p_type2': ...}
