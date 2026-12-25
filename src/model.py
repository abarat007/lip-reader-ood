"""Small 3D CNN + Bi-GRU lip-reading classifier. Input [B,1,30,64,128] -> logits [B,10]."""
import torch
import torch.nn as nn

import config


def block(cin, cout, kernel=(3, 5, 5)):
    pad = tuple(k // 2 for k in kernel)
    return nn.Sequential(
        nn.Conv3d(cin, cout, kernel, padding=pad, bias=False),
        nn.BatchNorm3d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool3d((1, 2, 2)),  # shrink space only: keep all 30 time steps for the GRU
    )


class LipReader(nn.Module):
    def __init__(self, num_classes=config.NUM_CLASSES, hidden=config.GRU_HIDDEN,
                 layers=config.GRU_LAYERS):
        super().__init__()
        self.cnn = nn.Sequential(block(1, 16), block(16, 32), block(32, 64, (3, 3, 3)))
        self.squeeze = nn.AdaptiveAvgPool3d((None, 2, 4))  # [B,64,T,2,4]
        self.gru = nn.GRU(64 * 2 * 4, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True,
                          dropout=config.GRU_DROPOUT if layers > 1 else 0.0)
        self.gru_drop = nn.Dropout(config.GRU_DROPOUT)
        self.head_drop = nn.Dropout(config.HEAD_DROPOUT)
        self.fc = nn.Linear(2 * hidden, num_classes)

    def features(self, x):
        """3D CNN part (frozen during few-shot calibration)."""
        f = self.squeeze(self.cnn(x))              # [B,C,T,h,w]
        B, C, T, h, w = f.shape
        return f.permute(0, 2, 1, 3, 4).reshape(B, T, C * h * w)

    def forward(self, x):
        seq, _ = self.gru(self.features(x))        # [B,T,2*hidden]
        seq = self.gru_drop(seq).mean(dim=1)       # mean-pool over time
        return self.fc(self.head_drop(seq))


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = LipReader()
    x = torch.randn(4, 1, config.T, config.H, config.W)
    y = m(x)
    n = count_params(m)
    print("features", tuple(m.features(x).shape), "logits", tuple(y.shape), "params", n)
    assert y.shape == (4, config.NUM_CLASSES)
    assert m.features(x).shape[1] >= 15
    assert n < config.MAX_PARAMS
    print("OK")
