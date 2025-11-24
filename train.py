import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score
from data import get_dataloaders
from model import create_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training on:", device)

DATASET_PATH = "./dataset"  # <---- Update folder path if needed
BATCH_SIZE = 32
EPOCHS = 10

train_loader, valid_loader, test_loader, num_classes = get_dataloaders(DATASET_PATH, BATCH_SIZE)
model = create_model(num_classes).to(device)

criterion = nn.NLLLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(images)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {running_loss/len(train_loader):.4f}")

# Validation Accuracy
model.eval()
predictions, actuals = [], []

with torch.no_grad():
    for images, labels in valid_loader:
        images, labels = images.to(device), labels.to(device)
        out = model(images)
        _, preds = torch.max(out, 1)
        predictions.extend(preds.cpu())
        actuals.extend(labels.cpu())

valid_acc = accuracy_score(actuals, predictions)
print(f"Validation Accuracy: {valid_acc*100:.2f}%")

# Save model
torch.save(model.state_dict(), "plant_disease_resnet50.pth")
print("Model saved successfully!")
