"""Autoencoder convolucional: reconstruccion de fotografias de CIFAR-10."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sin-ventana', action='store_true', help='Guardar el resultado sin abrir ventanas.')
    parser.add_argument('--epocas', type=int, default=20)
    args = parser.parse_args()
    import matplotlib
    if args.sin_ventana:
        matplotlib.use('Agg')
    if args.epocas < 1:
        parser.error("Las epocas deben ser positivas.")

    import copy
    import hashlib
    import os
    import random
    import time
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    SEMILLA = 42
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEMILLA)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 128
    epochs = args.epocas
    learning_rate = 1e-3
    cache = Path.home() / '.cache' / 'ejercicios_ia' / 'cifar10'
    print('Dispositivo:', device)
    print('PyTorch:', torch.__version__)
    print('Semilla:', SEMILLA)

    # Espejo de TensorFlow; se mantiene el MD5 verificado por torchvision.
    class CIFAR10(datasets.CIFAR10):
        url = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz'

    dataset = CIFAR10(root=cache, train=True, download=True,
                               transform=transforms.ToTensor())
    etiquetas = np.asarray(dataset.targets)
    rng = np.random.default_rng(SEMILLA)
    seleccion = []
    huellas = set()
    for clase in range(10):
        candidatos = rng.permutation(np.flatnonzero(etiquetas == clase))
        cantidad = 0
        for indice in candidatos:
            huella = hashlib.sha256(dataset.data[indice].tobytes()).digest()
            if huella in huellas:
                continue
            huellas.add(huella)
            seleccion.append(int(indice))
            cantidad += 1
            if cantidad == 1000:
                break
        assert cantidad == 1000

    seleccion = np.asarray(seleccion)
    train_ids, resto_ids = train_test_split(seleccion, test_size=2000,
        random_state=SEMILLA, stratify=etiquetas[seleccion])
    val_ids, test_ids = train_test_split(resto_ids, test_size=1000,
        random_state=SEMILLA, stratify=etiquetas[resto_ids])
    assert len(seleccion) == len(huellas) == 10000
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)

    generador = torch.Generator().manual_seed(SEMILLA)
    train_loader = DataLoader(Subset(dataset, train_ids.tolist()), batch_size=batch_size,
                              shuffle=True, generator=generador, num_workers=0)
    val_loader = DataLoader(Subset(dataset, val_ids.tolist()), batch_size=batch_size,
                            shuffle=False, num_workers=0)
    test_loader = DataLoader(Subset(dataset, test_ids.tolist()), batch_size=batch_size,
                             shuffle=False, num_workers=0)
    class_names = ['Avión', 'Automóvil', 'Ave', 'Gato', 'Ciervo',
                   'Perro', 'Rana', 'Caballo', 'Barco', 'Camión']
    print('Total seleccionado:', len(seleccion))
    print('Entrenamiento:', len(train_ids), '| Validación:', len(val_ids), '| Prueba:', len(test_ids))
    print('Imágenes por clase:', np.bincount(etiquetas[seleccion]).tolist())
    print('Forma de una imagen:', tuple(dataset[0][0].shape), '(canales, alto, ancho)')

    class ConvAutoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=8),
            )
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(64, 32, kernel_size=8),
                nn.ReLU(),
                nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.ReLU(),
                nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.Sigmoid(),
            )

        def forward(self, x):
            return self.decoder(self.encoder(x))


    model = ConvAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    with torch.no_grad():
        ejemplo, _ = next(iter(train_loader))
        salida = model(ejemplo.to(device))
        assert salida.shape == ejemplo.shape
        assert torch.isfinite(salida).all()
    print(model)
    print('Parámetros:', sum(p.numel() for p in model.parameters()))
    print('Entrada:', tuple(ejemplo.shape), '| Salida:', tuple(salida.shape))

    def evaluar(loader):
        model.eval()
        total = 0.0
        with torch.no_grad():
            for imagenes, _ in loader:
                imagenes = imagenes.to(device)
                total += criterion(model(imagenes), imagenes).item() * len(imagenes)
        return total / len(loader.dataset)


    historial_train, historial_val = [], []
    mejor_val = float('inf')
    mejor_estado = None
    mejor_epoca = 0
    inicio = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        acumulado = 0.0
        for imagenes, _ in train_loader:
            imagenes = imagenes.to(device)
            optimizer.zero_grad()
            reconstruidas = model(imagenes)
            loss = criterion(reconstruidas, imagenes)
            loss.backward()
            optimizer.step()
            acumulado += loss.item() * len(imagenes)
        train_mse = acumulado / len(train_loader.dataset)
        val_mse = evaluar(val_loader)
        historial_train.append(train_mse)
        historial_val.append(val_mse)
        if val_mse < mejor_val:
            mejor_val = val_mse
            mejor_estado = copy.deepcopy(model.state_dict())
            mejor_epoca = epoch + 1
        print(f'Época {epoch+1:02d}/{epochs}: MSE entrenamiento={train_mse:.6f}, '
              f'MSE validación={val_mse:.6f}', flush=True)

    model.load_state_dict(mejor_estado)
    segundos = time.perf_counter() - inicio
    print(f'Mejor época: {mejor_epoca}; tiempo: {segundos:.1f} segundos.')
    checkpoint = Path(__file__).with_suffix('.pt')
    torch.save({'estado': model.state_dict(), 'epocas': epochs, 'semilla': SEMILLA}, checkpoint)


    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, epochs + 1), historial_train, label='Entrenamiento')
    ax.plot(range(1, epochs + 1), historial_val, label='Validación')
    ax.set(xlabel='Época', ylabel='Error cuadrático medio', title='Aprendizaje del autoencoder: CIFAR-10')
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    if not args.sin_ventana:
        plt.show()
    plt.close(fig)

    test_mse = evaluar(test_loader)
    promedio = torch.from_numpy(dataset.data[train_ids].mean(axis=0).astype('float32'))
    promedio = promedio.permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
    mse_referencia = 0.0
    with torch.no_grad():
        for imagenes, _ in test_loader:
            imagenes = imagenes.to(device)
            mse_referencia += criterion(promedio.expand_as(imagenes), imagenes).item() * len(imagenes)
    mse_referencia /= len(test_loader.dataset)
    mejora = 100 * (1 - test_mse / mse_referencia)
    psnr_global = 10 * np.log10(1.0 / test_mse)
    print(f'Imágenes de prueba: {len(test_ids):,}')
    print(f'MSE del autoencoder: {test_mse:.6f}')
    print(f'MSE de la imagen promedio: {mse_referencia:.6f}')
    print(f'Reducción del MSE frente a la referencia: {mejora:.2f}%')
    print(f'PSNR calculada con el MSE global: {psnr_global:.2f} dB')

    clases_mostrar = [1, 3, 5, 7, 9]
    ids_mostrar = [next(int(i) for i in test_ids if etiquetas[i] == clase) for clase in clases_mostrar]
    imagenes = torch.stack([dataset[i][0] for i in ids_mostrar]).to(device)
    model.eval()
    with torch.no_grad():
        latentes = model.encoder(imagenes).flatten(1).cpu().numpy()
        reconstruidas = model(imagenes).cpu()
    originales = imagenes.cpu()
    fig, axes = plt.subplots(3, 5, figsize=(14, 7))
    for i, clase in enumerate(clases_mostrar):
        axes[0, i].imshow(originales[i].permute(1, 2, 0).numpy(), interpolation='nearest')
        axes[0, i].set_title('Original: ' + class_names[clase], fontsize=11)
        axes[0, i].axis('off')
        axes[1, i].bar(np.arange(64), latentes[i], color='#287271', width=0.85)
        axes[1, i].set_title('Vector latente: 64 valores', fontsize=10)
        axes[1, i].set_xticks([0, 31, 63])
        axes[1, i].tick_params(labelsize=8)
        axes[2, i].imshow(reconstruidas[i].permute(1, 2, 0).numpy(), interpolation='nearest')
        error = torch.mean((reconstruidas[i] - originales[i]) ** 2).item()
        axes[2, i].set_title(f'Reconstruida | MSE {error:.4f}', fontsize=10)
        axes[2, i].axis('off')
    fig.suptitle('Autoencoder convolucional: fotografías de animales y vehículos', fontsize=14)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=140)
    if not args.sin_ventana:
        plt.show()
    plt.close(fig)

if __name__ == '__main__':
    main()
