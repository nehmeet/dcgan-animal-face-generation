import torch
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
import torchvision.utils as vutils
import torch.nn as nn
import os
import shutil
import matplotlib.pyplot as plt
from PIL import Image

import os
os.listdir()

image_size = 128   # correct
channels = 3       # correct (RGB)
latent_dim = 100   # standard for DCGAN
g_feat = 64        # standard
d_feat = 64        # standard
batch_size = 128   # good if GPU can handle it
epochs = 128        # very reasonable
lr = 0.0001        # good for stable training
beta1 = 0.5        # DCGAN recommended

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

class FlatImageFolder(torch.utils.data.Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform
        self.images = []

        for dirpath, _, filenames in os.walk(root):
            for f in filenames:
                if f.lower().endswith(("jpg","jpeg","png","webp")):
                    self.images.append(os.path.join(dirpath, f))

        if len(self.images) == 0:
            raise ValueError(f"No images found in {root}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img


transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

dataset_path = "/kaggle/input/animal-faces/afhq/train"   
dataset = FlatImageFolder(dataset_path, transform)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

print("Total images:", len(dataset))

def init_weights(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            # Z: (N, 100, 1, 1)
            nn.ConvTranspose2d(latent_dim, g_feat*16, 4, 1, 0, bias=False),   # 1 → 4
            nn.BatchNorm2d(g_feat*16),
            nn.ReLU(True),

            nn.ConvTranspose2d(g_feat*16, g_feat*8, 4, 2, 1, bias=False),     # 4 → 8
            nn.BatchNorm2d(g_feat*8),
            nn.ReLU(True),

            nn.ConvTranspose2d(g_feat*8, g_feat*4, 4, 2, 1, bias=False),      # 8 → 16
            nn.BatchNorm2d(g_feat*4),
            nn.ReLU(True),

            nn.ConvTranspose2d(g_feat*4, g_feat*2, 4, 2, 1, bias=False),      # 16 → 32
            nn.BatchNorm2d(g_feat*2),
            nn.ReLU(True),

            nn.ConvTranspose2d(g_feat*2, g_feat, 4, 2, 1, bias=False),        # 32 → 64
            nn.BatchNorm2d(g_feat),
            nn.ReLU(True),

            nn.ConvTranspose2d(g_feat, channels, 4, 2, 1, bias=False),        # 64 → 128
            nn.Tanh()
        )

    def forward(self, z):
        return self.model(z)
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            # 128x128 → 64x64
            nn.Conv2d(3, d_feat, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            # 64x64 → 32x32
            nn.Conv2d(d_feat, d_feat*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_feat*2),
            nn.LeakyReLU(0.2, inplace=True),

            # 32x32 → 16x16
            nn.Conv2d(d_feat*2, d_feat*4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_feat*4),
            nn.LeakyReLU(0.2, inplace=True),

            # 16x16 → 8x8
            nn.Conv2d(d_feat*4, d_feat*8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_feat*8),
            nn.LeakyReLU(0.2, inplace=True),

            # 8x8 → 4x4
            nn.Conv2d(d_feat*8, d_feat*16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_feat*16),
            nn.LeakyReLU(0.2, inplace=True),

            # 4x4 → 1x1 → output
            nn.Conv2d(d_feat*16, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, img):
        return self.model(img).view(-1, 1)
G=Generator().to(device)
D=Discriminator().to(device)

G.apply(init_weights)
D.apply(init_weights)
criterion = nn.BCELoss()

lrD = 0.00004
lrG = 0.0001
optimG=torch.optim.Adam(G.parameters(),lr=lrG,betas=(beta1,0.999))
optimD=torch.optim.Adam(D.parameters(),lr=lrD,betas=(beta1,0.999))

fixed_noise = torch.randn(64, latent_dim, 1, 1, device=device)

os.makedirs("generated", exist_ok=True)
for epoch in range(epochs):

    for imgs in loader:
        imgs += 0.05 * torch.randn_like(imgs)
        imgs = imgs.to(device)
        curr_batch = imgs.size(0)

        real = torch.empty(curr_batch, 1).uniform_(0.8, 1.0).to(device)
        fake = torch.zeros(curr_batch, 1).to(device)

        # ------------------------------
        #       Train Discriminator
        # ------------------------------
        optimD.zero_grad()

        predReal = D(imgs)
        lossReal = criterion(predReal, real)

        noise = torch.randn(curr_batch, latent_dim, 1, 1, device=device)
        fakeImgs = G(noise)
        predFake = D(fakeImgs.detach())
        lossFake = criterion(predFake, fake)

        lossD = lossReal + lossFake
        lossD.backward()
        optimD.step()

        # ------------------------------
        #       Train Generator
        # ------------------------------
        optimG.zero_grad()
        preds = D(fakeImgs)
        lossG = criterion(preds, real)
        lossG.backward()
        optimG.step()

    print(f"Epoch {epoch+1}/{epochs}  |  Loss D: {lossD.item():.4f}  Loss G: {lossG.item():.4f}")

    # ------------------------------
    #     Generate sample image
    # ------------------------------
    if epoch<5 or epoch>90:
        with torch.no_grad():
            fake_grid = G(fixed_noise).cpu()
            vutils.save_image(fake_grid,
                              f"generated/epoch_{epoch+1}.png",
                              normalize=True,
                              nrow=8)
    
            img = Image.open(f"generated/epoch_{epoch+1}.png")
            plt.figure(figsize=(6,6))
            plt.imshow(img)
            plt.axis("off")
            plt.show()

torch.save(G.state_dict(), "/kaggle/working/generator_final.pth")
torch.save(D.state_dict(), "/kaggle/working/discriminator_final.pth")

torch.save(optimG.state_dict(), "/kaggle/working/optimG_final.pth")
torch.save(optimD.state_dict(), "/kaggle/working/optimD_final.pth")

print("Saved successfully!")

G.load_state_dict(torch.load("/kaggle/working/generator_final.pth", map_location=device))
D.load_state_dict(torch.load("/kaggle/working/discriminator_final.pth", map_location=device))

optimG.load_state_dict(torch.load("/kaggle/working/optimG_final.pth"))
optimD.load_state_dict(torch.load("/kaggle/working/optimD_final.pth"))

G.to(device)
D.to(device)

print("✅ Model and optimizer loaded")

fixed_noise2 = torch.randn(64, latent_dim, 1, 1, device=device)
with torch.no_grad():
        fake_grid = G(fixed_noise2).cpu()
        vutils.save_image(fake_grid,
                          f"generated/gen2.png",
                          normalize=True,
                          nrow=8)

        img = Image.open(f"generated/gen2.png")
        plt.figure(figsize=(6,6))
        plt.imshow(img)
        plt.axis("off")
        plt.show()

fixed_noise3 = torch.randn(64, latent_dim, 1, 1, device=device)
with torch.no_grad():
        fake_grid = G(fixed_noise3).cpu()
        vutils.save_image(fake_grid,
                          f"generated/gen3.png",
                          normalize=True,
                          nrow=8)

        img = Image.open(f"generated/gen3.png")
        plt.figure(figsize=(6,6))
        plt.imshow(img)
        plt.axis("off")
        plt.show()