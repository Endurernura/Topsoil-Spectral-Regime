from torch import nn
class SpectralCNN(nn.Sequential):
    def forward(self, spectra):
        for layer in self:
            spectra=layer(spectra)
        return spectra
