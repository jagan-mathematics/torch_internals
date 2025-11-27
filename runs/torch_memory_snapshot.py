import torch
import torchvision.transforms as T
from torchvision.models import resnet18

# --------------------------------------------------------
# Enable CUDA memory tracking
# --------------------------------------------------------
torch.cuda.memory._record_memory_history(
    enabled="all"
)

device = "cuda"

# --------------------------------------------------------
# Load pretrained model
# --------------------------------------------------------
model = resnet18(weights="IMAGENET1K_V1").to(device)
model.eval()

# --------------------------------------------------------
# Preprocess pipeline
# --------------------------------------------------------
transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

# Dummy image (normally load from PIL)
x = torch.randn(1, 3, 224, 224, device=device)

# --------------------------------------------------------
# Inference
# --------------------------------------------------------
with torch.no_grad():
    output = model(x)

torch.cuda.synchronize()

# --------------------------------------------------------
# Dump CUDA memory events
# --------------------------------------------------------
torch.cuda.memory._dump_snapshot("cuda_pretrained_inference.pickle")

print("Inference complete. Snapshot saved.")
