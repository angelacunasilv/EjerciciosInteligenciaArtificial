"""
Arquitecturas de red que no vienen en ninguna librería instalable.

- SIGGRAPHGenerator: colorización automática de fotos en blanco y negro.
  Zhang et al., "Real-Time User-Guided Image Colorization with Learned Deep Priors",
  SIGGRAPH 2017. Código original: https://github.com/richzhang/colorization (BSD-2).

- AnimeGenerator: AnimeGANv2 (estilo anime).
  Implementación PyTorch: https://github.com/bryandlee/animegan2-pytorch (MIT).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Colorización (SIGGRAPH 2017)
# ======================================================================
def _convs(canales_in, canales_out, n, dilatacion=1):
    """n convoluciones 3x3 + ReLU, seguidas de BatchNorm (bloque del paper)."""
    capas = []
    for i in range(n):
        capas += [nn.Conv2d(canales_in if i == 0 else canales_out, canales_out, 3, 1,
                            padding=dilatacion, dilation=dilatacion, bias=True), nn.ReLU(True)]
    return capas + [nn.BatchNorm2d(canales_out)]


class SIGGRAPHGenerator(nn.Module):
    """Entrada: canal L (luminosidad, 0-100). Salida: canales a,b (color) del espacio Lab."""

    def __init__(self, clases=529):
        super().__init__()
        self.model1 = nn.Sequential(*_convs(4, 64, 2))
        self.model2 = nn.Sequential(*_convs(64, 128, 2))
        self.model3 = nn.Sequential(*_convs(128, 256, 3))
        self.model4 = nn.Sequential(*_convs(256, 512, 3))
        self.model5 = nn.Sequential(*_convs(512, 512, 3, dilatacion=2))
        self.model6 = nn.Sequential(*_convs(512, 512, 3, dilatacion=2))
        self.model7 = nn.Sequential(*_convs(512, 512, 3))

        self.model8up = nn.Sequential(nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=True))
        self.model3short8 = nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1, bias=True))
        self.model8 = nn.Sequential(nn.ReLU(True), *_convs(256, 256, 2))

        self.model9up = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=True))
        self.model2short9 = nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1, bias=True))
        self.model9 = nn.Sequential(nn.ReLU(True), nn.Conv2d(128, 128, 3, 1, 1, bias=True),
                                    nn.ReLU(True), nn.BatchNorm2d(128))

        self.model10up = nn.Sequential(nn.ConvTranspose2d(128, 128, 4, 2, 1, bias=True))
        self.model1short10 = nn.Sequential(nn.Conv2d(64, 128, 3, 1, 1, bias=True))
        self.model10 = nn.Sequential(nn.ReLU(True), nn.Conv2d(128, 128, 3, 1, 1, bias=True),
                                     nn.LeakyReLU(negative_slope=0.2))

        self.model_class = nn.Sequential(nn.Conv2d(256, clases, 1, bias=True))
        self.model_out = nn.Sequential(nn.Conv2d(128, 2, 1, bias=True), nn.Tanh())

    def forward(self, l):
        ab = torch.zeros_like(l).repeat(1, 2, 1, 1)
        mascara = torch.zeros_like(l)
        x = torch.cat(((l - 50.0) / 100.0, ab, mascara), dim=1)

        c1 = self.model1(x)
        c2 = self.model2(c1[:, :, ::2, ::2])
        c3 = self.model3(c2[:, :, ::2, ::2])
        c4 = self.model4(c3[:, :, ::2, ::2])
        c7 = self.model7(self.model6(self.model5(c4)))
        c8 = self.model8(self.model8up(c7) + self.model3short8(c3))
        c9 = self.model9(self.model9up(c8) + self.model2short9(c2))
        c10 = self.model10(self.model10up(c9) + self.model1short10(c1))
        return self.model_out(c10) * 110.0


# ======================================================================
# AnimeGANv2
# ======================================================================
class _ConvNormLReLU(nn.Sequential):
    def __init__(self, cin, cout, k=3, stride=1, padding=1, groups=1, bias=False):
        super().__init__(
            nn.ReflectionPad2d(padding),
            nn.Conv2d(cin, cout, k, stride, 0, groups=groups, bias=bias),
            nn.GroupNorm(1, cout, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )


class _InvertedResBlock(nn.Module):
    def __init__(self, cin, cout, expansion=2):
        super().__init__()
        self.residual = cin == cout
        medio = int(round(cin * expansion))
        capas = []
        if expansion != 1:
            capas.append(_ConvNormLReLU(cin, medio, k=1, padding=0))
        capas.append(_ConvNormLReLU(medio, medio, groups=medio, bias=True))
        capas.append(nn.Conv2d(medio, cout, 1, bias=False))
        capas.append(nn.GroupNorm(1, cout, affine=True))
        self.layers = nn.Sequential(*capas)

    def forward(self, x):
        y = self.layers(x)
        return x + y if self.residual else y


class AnimeGenerator(nn.Module):
    """Entrada y salida: imagen RGB en rango [-1, 1]."""

    def __init__(self):
        super().__init__()
        self.block_a = nn.Sequential(
            _ConvNormLReLU(3, 32, k=7, padding=3),
            _ConvNormLReLU(32, 64, stride=2, padding=(0, 1, 0, 1)),
            _ConvNormLReLU(64, 64))
        self.block_b = nn.Sequential(
            _ConvNormLReLU(64, 128, stride=2, padding=(0, 1, 0, 1)),
            _ConvNormLReLU(128, 128))
        self.block_c = nn.Sequential(
            _ConvNormLReLU(128, 128),
            _InvertedResBlock(128, 256, 2),
            _InvertedResBlock(256, 256, 2),
            _InvertedResBlock(256, 256, 2),
            _InvertedResBlock(256, 256, 2),
            _ConvNormLReLU(256, 128))
        self.block_d = nn.Sequential(_ConvNormLReLU(128, 128), _ConvNormLReLU(128, 128))
        self.block_e = nn.Sequential(
            _ConvNormLReLU(128, 64),
            _ConvNormLReLU(64, 64),
            _ConvNormLReLU(64, 32, k=7, padding=3))
        self.out_layer = nn.Sequential(nn.Conv2d(32, 3, 1, bias=False), nn.Tanh())

    def forward(self, x):
        out = self.block_a(x)
        mitad = out.shape[-2:]
        out = self.block_c(self.block_b(out))
        out = F.interpolate(out, mitad, mode="bilinear", align_corners=True)
        out = self.block_d(out)
        out = F.interpolate(out, x.shape[-2:], mode="bilinear", align_corners=True)
        return self.out_layer(self.block_e(out))
