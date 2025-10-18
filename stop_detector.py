import torch, torchvision, random
import torch.nn as nn
from torchvision.utils import draw_bounding_boxes
from torchvision.transforms.functional import to_pil_image
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
device = "cuda" if torch.cuda.is_available() else "cpu"

#synthetic dataset (taken from online)
class SyntheticStopSignDataset(Dataset):
    def __init__(self, n=40, image_size=100):
        self.n = n
        self.image_size = image_size

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        img = Image.new("RGB", (self.image_size, self.image_size), (30, 30, 30))
        draw = ImageDraw.Draw(img)

        has_stop = random.random() > 0.5
        boxes, labels = [], []

        if has_stop:
            x1, y1 = random.randint(20, 50), random.randint(20, 50)
            size = random.randint(20, 30)
            x2, y2 = x1 + size, y1 + size
            draw.rectangle([x1, y1, x2, y2], fill=(200, 0, 0))
            boxes.append([x1, y1, x2, y2])
            labels.append(1)  

        for _ in range(random.randint(1, 3)):
            x1, y1 = random.randint(0, 70), random.randint(0, 70)
            x2, y2 = x1 + random.randint(10, 20), y1 + random.randint(10, 20)
            draw.rectangle([x1, y1, x2, y2], fill=(80, 80, 80))


        img_t = torchvision.transforms.ToTensor()(img)


        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)

        target = {"boxes": boxes_t, "labels": labels_t}
        return img_t, target

# Create dataset and loader
train_ds = SyntheticStopSignDataset(60)
val_ds   = SyntheticStopSignDataset(20)
train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))
val_loader   = DataLoader(val_ds, batch_size=4, collate_fn=lambda x: tuple(zip(*x)))

#pretrained detector 
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")

num_classes = 2
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)
model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

#train loop
for epoch in range(5):
    model.train()
    total_loss = 0
    for imgs, targets in train_loader:
        imgs = [img.to(device) for img in imgs]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(imgs, targets)
        loss = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1} | avg train loss: {total_loss/len(train_loader):.4f}")

model.eval()
imgs, targets = next(iter(val_loader))
with torch.no_grad():
    preds = model([img.to(device) for img in imgs])

# visualize
for i in range(len(imgs)):
    img = (imgs[i]*255).byte()
    boxes = preds[i]["boxes"]
    scores = preds[i]["scores"]
    keep = scores > 0.5
    drawn = draw_bounding_boxes(img, boxes[keep], colors="red", width=2)
    to_pil_image(drawn).show()