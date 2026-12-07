"""
Autoencoder Convolucional con un dataset de PRENDAS DE ROPA (Fashion-MNIST).

¿Qué es un autoencoder?
  Es una red que aprende a COMPRIMIR una imagen en pocos números (el "vector latente")
  y luego a RECONSTRUIRLA a partir de esos números.
    imagen (28x28 = 784 píxeles) --ENCODER--> 64 números --DECODER--> imagen (28x28)
  Si la imagen reconstruida se parece a la original, la red aprendió qué es lo
  importante de cada prenda (la silueta, las mangas, la suela del zapato, etc.).

Dataset: Fashion-MNIST (Zalando)
  70,000 imágenes en escala de grises de 28x28 con 10 tipos de prenda:
  camiseta, pantalón, suéter, vestido, abrigo, sandalia, camisa, tenis, bolso y bota.
  60,000 son para entrenar y 10,000 para probar.
  Se descarga solo la primera vez que se ejecuta el script (carpeta data/).

Requisitos:
    pip install torch torchvision matplotlib

Ejecutar desde esta carpeta:
    python autoencoder_ropa.py

Genera 3 archivos en esta misma carpeta:
    autoencoder_ropa.pth      -> los pesos del modelo entrenado
    perdida.png               -> gráfica de cómo bajó el error
    reconstrucciones.png      -> Original | Vector latente | Reconstruida
"""

import os

import matplotlib.pyplot as plt             # para las gráficas
import torch                                # PyTorch: la librería de redes neuronales
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

AQUI = os.path.dirname(os.path.abspath(__file__))     # carpeta de este script
DIR_DATOS = os.path.join(AQUI, "data")                # aquí se descarga el dataset

# Nombres de las 10 clases de Fashion-MNIST, en español
class_names = ["Camiseta", "Pantalón", "Suéter", "Vestido", "Abrigo",
               "Sandalia", "Camisa", "Tenis", "Bolso", "Bota"]

# ----------------------------------------------------------------------
# 1. Configuración
# ----------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # usa GPU si hay, si no CPU
batch_size = 128          # cuántas imágenes se procesan a la vez
epochs = 30               # cuántas veces se recorre todo el dataset
learning_rate = 1e-3      # qué tan grandes son los pasos al corregir los pesos
torch.manual_seed(0)      # semilla: así cada ejecución da los mismos resultados

# ----------------------------------------------------------------------
# 2. Dataset de ropa
# ----------------------------------------------------------------------
# Preprocesamiento: ToTensor pasa cada imagen a un tensor con valores entre 0 y 1
transform = transforms.ToTensor()

# Si no está en la carpeta data/, se descarga automáticamente
train_dataset = datasets.FashionMNIST(DIR_DATOS, train=True, download=True, transform=transform)
test_dataset = datasets.FashionMNIST(DIR_DATOS, train=False, download=True, transform=transform)
print(f"Dataset: Fashion-MNIST")
print(f"  {len(train_dataset)} imágenes de entrenamiento, {len(test_dataset)} de prueba")
print(f"  {len(class_names)} prendas: {class_names}")

# El DataLoader entrega las imágenes en lotes de 128 y en orden aleatorio
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)


# ----------------------------------------------------------------------
# 3. Arquitectura del Autoencoder Convolucional
# ----------------------------------------------------------------------
class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        # ENCODER: comprime la imagen. Cada capa la hace más chica y con más "canales"
        # (cada canal detecta un patrón: bordes, esquinas, curvas...)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),   # 28x28 -> 14x14, 16 canales
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 14x14 -> 7x7, 32 canales
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=7),                       # 7x7 -> 1x1, 64 canales
        )                                                           # = VECTOR LATENTE de 64 números

        # DECODER: hace lo contrario. A partir de los 64 números reconstruye la imagen.
        # ConvTranspose2d "agranda" la imagen (lo opuesto a Conv2d con stride)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=7),              # 1x1 -> 7x7
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),  # 7x7 -> 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),   # 14x14 -> 28x28
            nn.Sigmoid(),                                           # deja los píxeles entre 0 y 1
        )

    def forward(self, x):
        # imagen -> comprimir -> reconstruir
        return self.decoder(self.encoder(x))


model = ConvAutoencoder().to(device)
criterion = nn.MSELoss()      # error = promedio de (pixel_reconstruido - pixel_original)^2
optimizer = optim.Adam(model.parameters(), lr=learning_rate)   # corrige los pesos para bajar el error

# ----------------------------------------------------------------------
# 4. Entrenamiento
# ----------------------------------------------------------------------
# Es NO supervisado: no se usan las etiquetas. La "respuesta correcta" es la misma imagen.
print("Iniciando entrenamiento del Autoencoder Convolucional...", flush=True)
historial = []                         # pérdida de cada época, para graficarla
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for img, _ in train_loader:        # "_" = la etiqueta, que no se usa
        img = img.to(device)
        output = model(img)            # 1. la red reconstruye las imágenes
        loss = criterion(output, img)  # 2. se compara la reconstrucción con la original
        optimizer.zero_grad()          # 3. se borran los cálculos anteriores
        loss.backward()                # 4. se calcula cómo cambiar cada peso para bajar el error
        optimizer.step()               # 5. se actualizan los pesos
        running_loss += loss.item() * img.size(0)
    epoch_loss = running_loss / len(train_loader.dataset)    # error promedio de la época
    historial.append(epoch_loss)
    print(f"Época [{epoch + 1}/{epochs}], Pérdida (MSE): {epoch_loss:.4f}", flush=True)
print("¡Entrenamiento finalizado con éxito!")

# Se guarda el modelo entrenado
torch.save(model.state_dict(), os.path.join(AQUI, "autoencoder_ropa.pth"))

# Error con las imágenes de prueba (que la red nunca vio al entrenar).
# Si es parecido al de entrenamiento, la red generaliza bien (no solo memorizó).
model.eval()
with torch.no_grad():                  # no se entrena, solo se evalúa
    test_loss = sum(criterion(model(x.to(device)), x.to(device)).item() * x.size(0)
                    for x, _ in DataLoader(test_dataset, batch_size=256)) / len(test_dataset)
print(f"Pérdida (MSE) en prueba: {test_loss:.4f}")

# ----------------------------------------------------------------------
# 5. Visualización: Original | Vector latente | Reconstruida
# ----------------------------------------------------------------------
# Se toman 5 imágenes de prueba al azar
test_loader = DataLoader(test_dataset, batch_size=5, shuffle=True)
with torch.no_grad():
    images, labels = next(iter(test_loader))
    images = images.to(device)
    latent_vector = model.encoder(images).view(images.size(0), -1)   # los 64 números de cada imagen
    reconstructed = model(images)                                    # la imagen reconstruida

# Se pasan a numpy para poder graficarlas
images = images.cpu().numpy()
latent_vector = latent_vector.cpu().numpy()
reconstructed = reconstructed.cpu().numpy()

fig, axes = plt.subplots(3, 5, figsize=(15, 8))
for i in range(5):
    # Fila 1: imagen original
    axes[0, i].imshow(images[i, 0], cmap="gray")
    axes[0, i].axis("off")
    axes[0, i].set_title(f"Original:\n{class_names[labels[i]]}", fontsize=10, fontweight="bold")

    # Fila 2: los 64 números del vector latente (así "ve" la red a la prenda)
    axes[1, i].bar(range(64), latent_vector[i], color="teal", alpha=0.8)
    axes[1, i].set_xlim(0, 64)
    axes[1, i].set_title("Vector Latente (64D)", fontsize=10)
    axes[1, i].tick_params(axis="both", which="both", bottom=False, top=False, labelbottom=False)

    # Fila 3: imagen reconstruida solo a partir de esos 64 números
    axes[2, i].imshow(reconstructed[i, 0], cmap="gray")
    axes[2, i].axis("off")
    axes[2, i].set_title("Reconstruida", fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(AQUI, "reconstrucciones.png"), dpi=110)

# Gráfica de cómo bajó el error durante el entrenamiento
plt.figure(figsize=(7, 4))
plt.plot(range(1, epochs + 1), historial, marker="o")
plt.title("Pérdida de entrenamiento (MSE)")
plt.xlabel("Época")
plt.ylabel("MSE")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(AQUI, "perdida.png"), dpi=110)
plt.show()
