"""Active QDVE-Net path, with one encoder shared between the two camera views."""
import torch
from torch import nn
from torchvision import models

from inputs import CFG


def backbone(name):
    if name == "resnet18":
        encoder = models.resnet18(weights=None)
        encoder.fc = nn.Identity()
        return encoder
    if name == "mobilenet_v3_small":
        encoder = models.mobilenet_v3_small(weights=None)
        encoder.classifier, width = nn.Identity(), 576
    elif name == "efficientnet_b0":
        encoder = models.efficientnet_b0(weights=None)
        encoder.classifier, width = nn.Identity(), 1280
    elif name == "convnext_tiny":
        encoder = models.convnext_tiny(weights=None)
        encoder.classifier[-1], width = nn.Identity(), 768
    elif name == "swin_t":
        encoder = models.swin_t(weights=None)
        encoder.head, width = nn.Identity(), 768
    else:
        raise ValueError(f"Unknown backbone: {name}")
    return nn.Sequential(encoder, nn.Linear(width, 512))


def head(width):
    return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 9))


class QDVENet(nn.Module):
    """Input shapes: images [B,2,224,392,3] in 0..255, environment [B,564], views [B,2]."""

    def __init__(self, encoder=CFG["backbone"]):
        super().__init__()
        self.backbone = backbone(encoder)
        self.visual = nn.Sequential(nn.Linear(1026, 256), nn.ReLU(), nn.Dropout(0.3))
        self.flat = nn.Sequential(nn.Linear(564, 256), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(256, 64), nn.ReLU())
        self.image_head, self.environment_head, self.fusion_head = head(256), head(64), head(320)
        for name in ("mean", "std"):
            self.register_buffer(name, torch.tensor(CFG["normalization_" + name]).view(1, 1, 3, 1, 1))

    def image_features(self, images, views):
        x = images.permute(0, 1, 4, 2, 3).float() / 255
        x = (x - self.mean) / self.std
        keep = views.flatten()
        features = x.new_zeros(len(images) * 2, 512)
        if keep.any():
            features[keep] = self.backbone(x.flatten(0, 1)[keep]).to(features.dtype)
        return self.visual(torch.cat((features.view(len(images), 1024), views.float()), dim=1))

    def forward(self, images, environment, views):
        if environment.shape != (len(images), 564) or views.shape != (len(images), 2):
            raise ValueError("Expected 564 environmental entries and two view flags per record")
        views = views.bool()
        visual, history = self.image_features(images, views), self.flat(environment)
        image_ok = views.any(1)
        env_ok = (~environment[:, 142:284].bool()).any(1)
        image = self.image_head(visual)
        env = self.environment_head(history)
        joint = self.fusion_head(torch.cat((visual, history), dim=1))
        logits = torch.where((image_ok & env_ok)[:, None], joint,
                             torch.where(image_ok[:, None], image, env))
        return dict(logits=logits, image_logits=image, environment_logits=env,
                    available=image_ok | env_ok, image_available=image_ok,
                    environment_available=env_ok)


def predict(output):
    """Class -1 and a zero probability row mark abstention."""
    available = output["available"]
    p = output["logits"].float().softmax(1).masked_fill(~available[:, None], 0)
    return p, p.argmax(1).masked_fill(~available, -1)


def objective(output, y):
    """Each cross-entropy uses its own eligible subset, including the primary routed output."""
    def ce(field, flag):
        z, ok = output[field], output[flag]
        return nn.functional.cross_entropy(z[ok], y[ok]) if ok.any() else z.sum() * 0

    alpha = CFG["auxiliary_weight"]
    return (ce("logits", "available") + alpha * ce("image_logits", "image_available")
            + alpha * ce("environment_logits", "environment_available"))
