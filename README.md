# GANs and Autoencoders

Adversarial and autoencoding models written in PyTorch for three kinds of scientific data.

| Data | Models |
|---|---|
| EuroSAT, 13-band satellite images | f-GAN, BiGAN, WGAN-GP |
| MIT-BIH ECG beats | cyclical β-VAE, spherical VQ-VAE, StarGAN-1D |
| ModelNet40 point clouds | Sinkhorn autoencoder, sliced-Wasserstein autoencoder |

![ECG beat translated from normal to arrhythmia and back](figures/ecg_translation.png)

## Results

- **WGAN-GP:** Fréchet feature distance 27.8, against 1.7 between two sets of real images. Features come from a small CNN I trained (96.4% validation accuracy), so the value cannot be compared with published FID.
- **Cyclical β-VAE:** latent dimensions switch off as β rises and recover when it resets (plot below).
- The f-GAN was trained for only five epochs, to study its losses and gradients. Its samples are not converged.

![Active latent dimensions under a cyclical beta schedule](figures/cyclical_beta.png)
![Sinkhorn autoencoder reconstruction](figures/sinkhorn_reconstruction.png)

## Running it

```bash
pip install -r requirements.txt
jupyter lab gans_and_autoencoders.ipynb
```

Put `EuroSAT_MS`, `mitdb` and `ModelNet40` under `data/`. The MIT-BIH records can be downloaded by the notebook. The saved outputs come from my original run. Cells were edited and rerun in places, so execution numbers are not in order.

## References

- Nowozin et al. (2016), [f-GAN](https://arxiv.org/abs/1606.00709)
- Donahue et al. (2017), [Adversarial Feature Learning (BiGAN)](https://arxiv.org/abs/1605.09782)
- Gulrajani et al. (2017), [Improved Training of Wasserstein GANs](https://arxiv.org/abs/1704.00028)

## Notes

Written for the *Advanced Deep Representation Learning* course at the Indian Institute of Science, 2026. Datasets and checkpoints are not included.
