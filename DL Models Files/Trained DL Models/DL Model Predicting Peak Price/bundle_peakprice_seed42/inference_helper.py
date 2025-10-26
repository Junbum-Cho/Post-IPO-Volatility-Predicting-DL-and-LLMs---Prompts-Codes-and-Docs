# Inference helper: peak price (abs) + peak % (decimal)
import json, torch, numpy as np

class MoEModel(torch.nn.Module):
    def __init__(self, T, Fdim, hid=128, expert_hid=64):
        super().__init__()
        self.gru = torch.nn.GRU(input_size=Fdim, hidden_size=hid, batch_first=True)
        self.proj = torch.nn.Linear(hid, hid)
        self.gate = torch.nn.Sequential(torch.nn.LayerNorm(hid), torch.nn.ReLU(), torch.nn.Linear(hid, 2))
        def expert():
            return torch.nn.Sequential(torch.nn.LayerNorm(hid), torch.nn.ReLU(),
                                       torch.nn.Linear(hid, expert_hid), torch.nn.ReLU(),
                                       torch.nn.Linear(expert_hid, 1))
        self.expert1 = expert(); self.expert2 = expert()
    def forward(self, x):
        h,_ = self.gru(x)
        z = torch.relu(self.proj(h[:, -1, :]))
        gate_logits = self.gate(z)
        g = torch.softmax(gate_logits, dim=-1)
        y1 = self.expert1(z); y2 = self.expert2(z)
        y_pred = g[:, :1]*y1 + g[:, 1:]*y2   # log1p(peak_pct)
        return y_pred.squeeze(-1), gate_logits

def load_model(weights_path, config_path=None, device=None, T=None, F=None, hid=128, expert_hid=64):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.load(open(config_path)) if (config_path is not None) else {}
    T = T or int(cfg.get("WEEK_LEN", 5)); F = F or int(cfg.get("Fdim", 12))
    m = MoEModel(T=T, Fdim=F, hid=cfg.get("moe",{}).get("hid",hid), expert_hid=cfg.get("moe",{}).get("expert_hid",expert_hid)).to(device)
    m.load_state_dict(torch.load(weights_path, map_location=device))
    m.eval()
    return m, cfg

@torch.no_grad()
def predict_peak_price(model, Xw, ipo_price, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xb = torch.tensor(Xw, dtype=torch.float32, device=device)   # [1,T,F]
    ylog, glog = model(xb)
    peak_pct = float(torch.expm1(ylog).cpu().numpy().reshape(-1)[0])       # decimal
    g = torch.softmax(glog, dim=-1).cpu().numpy()
    p_type1, p_type2 = float(g[0,0]), float(g[0,1])
    peak_price = float(ipo_price) * (1.0 + peak_pct)                        # absolute price
    return {"peak_price_pred": peak_price, "peak_pct_pred": peak_pct,
            "p_type1": p_type1, "p_type2": p_type2}
