import torch
import torch.nn as nn

LATENT_DIM = 512
DIFFUSION_STEPS = 50


class DiffusionSchedule:

    def __init__(self, steps, device):
        beta = torch.linspace(1e-4, 0.02, steps)
        self.alpha = (1 - beta).to(device)
        self.alpha_bar = torch.cumprod(self.alpha, dim=0).to(device)


class FusionNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.audio_classifier = nn.Linear(512, 6)
        self.video_classifier = nn.Linear(512, 6)

        self.fusion = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, audio, video):
        audio_logits = self.audio_classifier(audio)
        video_logits = self.video_classifier(video)

        fused = torch.cat([audio, video], dim=1)   
        fused = self.fusion(fused)                  

        return fused, audio_logits, video_logits


class Denoiser(nn.Module):

    def __init__(self):
        super().__init__()

        self.time_embed = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )

        self.backbone = nn.Sequential(
            nn.Linear(LATENT_DIM + 64, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU()
        )

        self.v_head = nn.Linear(512, LATENT_DIM)
        self.cls_head = nn.Linear(512, 6)

    def forward(self, x, t):
        t_emb = self.time_embed(t.unsqueeze(1).float())   
        h = torch.cat([x, t_emb], dim=1)                  
        h = self.backbone(h)                               

        v = self.v_head(h)                                 
        logits = self.cls_head(h)                          

        return v, logits