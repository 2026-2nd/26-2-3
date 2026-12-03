"""Small one-channel CNN. Axes, titles and plot colours are never model inputs."""

from torch import nn

ARCHITECTURE_ID = "BeginnerCNN_16_32_64_s2"


class BeginnerCNN(nn.Module):
    """Input (batch, 1, mel, time); first Conv stride 2; one logit per track."""

    def __init__(self):
        super().__init__()
        blocks = []
        previous = 1
        for index, channels in enumerate((16, 32, 64)):
            blocks.extend([
                nn.Conv2d(previous, channels, kernel_size=3, padding=1,
                          stride=2 if index == 0 else 1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2),
            ])
            previous = channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, 1)

    def forward(self, inputs):
        hidden = self.pool(self.features(inputs)).flatten(1)
        return self.classifier(hidden).squeeze(1)
