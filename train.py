import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
import argparse
import os
import sys
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from model import SimpleCNN
from utils import SupervisedDataset, load_dataset_wifi, add_white_noise


# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.dirname(current_dir)
# sys.path.append(parent_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="Toy project: RF Fingerprinting with CNN")

    parser.add_argument('--data_path', type=str, default='dataset_wifi/x310_warmup.npz', help='Path to .npz file')

    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=500, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--patience', type=int, default=50, help='Early stopping patience')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--save_path', type=str, default='best_model.pth', help='Path to save best model')

    return parser.parse_args()



def train_one_epoch(model, loader, criterion, optimizer, device, epoch=None):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc=f'Epoch {epoch+1} [Train]' if epoch is not None else 'Training', 
                leave=False, ncols=100)
    
    for batch_idx, (inputs, labels) in enumerate(pbar):
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Update progress bar with current metrics
        current_loss = total_loss / (batch_idx + 1)
        current_acc = 100. * correct / total
        pbar.set_postfix({'Loss': f'{current_loss:.4f}', 'Acc': f'{current_acc:.2f}%'})
    
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def validate(model, loader, criterion, device, epoch=None):
    """Validate the model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc=f'Epoch {epoch+1} [Val]' if epoch is not None else 'Validation', 
                leave=False, ncols=100)
    
    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(pbar):
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar with current metrics
            current_loss = total_loss / (batch_idx + 1)
            current_acc = 100. * correct / total
            pbar.set_postfix({'Loss': f'{current_loss:.4f}', 'Acc': f'{current_acc:.2f}%'})
    
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def test_and_plot_confusion_matrix(model, loader, device, num_classes, save_path='confusion_matrix.png'):
    """Test the model and plot confusion matrix"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Testing', ncols=100)
        for inputs, labels in pbar:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            
            # Update progress bar
            current_acc = 100. * np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
            pbar.set_postfix({'Acc': f'{current_acc:.2f}%'})
        
        pbar.close()
    
    # Calculate accuracy
    accuracy = 100. * np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
    print(f'\nTest Accuracy: {accuracy:.2f}%')
    
    # Compute confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Plot confusion matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix (Test Accuracy: {accuracy:.2f}%)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Confusion matrix saved to {save_path}')
    plt.close()
    
    # Print classification report
    print('\nClassification Report:')
    print(classification_report(all_labels, all_preds))
    
    return accuracy, cm


def test_with_different_snr(model, test_data, test_labels, device, snr_range=(0, 40), snr_step=5, batch_size=64, save_path='snr_test_results.png'):
    """
    Test model performance at different SNR levels
    
    Args:
        model: Trained model
        test_data: Test data (numpy array, complex)
        test_labels: Test labels (numpy array)
        device: Device to run on
        snr_range: Tuple (min_snr, max_snr) in dB
        snr_step: Step size for SNR in dB
        batch_size: Batch size for testing
        save_path: Path to save the SNR vs accuracy plot
    """
    model.eval()
    snr_values = list(range(snr_range[0], snr_range[1] + 1, snr_step))
    accuracies = []
    
    print(f'\n{"="*60}')
    print(f'Testing model at different SNR levels (0 dB to 40 dB)')
    print(f'{"="*60}')
    
    criterion = nn.CrossEntropyLoss()
    
    for snr_db in tqdm(snr_values, desc='SNR Testing', ncols=100):
        # Create dataset with fixed SNR noise
        test_dataset_snr = SupervisedDataset(
            test_data, test_labels, 
            augment=True,  # Enable augmentation to add noise
            fixed_snr_db=snr_db
        )
        test_loader_snr = DataLoader(
            test_dataset_snr, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=0
        )
        
        # Test at this SNR
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader_snr:
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        accuracy = 100. * correct / total
        accuracies.append(accuracy)
        
        print(f'SNR: {snr_db:3d} dB  |  Accuracy: {accuracy:6.2f}%')
    
    # Plot SNR vs Accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(snr_values, accuracies, 'o-', linewidth=2, markersize=8, color='#2E86AB')
    plt.xlabel('SNR (dB)', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Model Performance vs SNR', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xlim(snr_range[0] - 2, snr_range[1] + 2)
    plt.ylim(max(0, min(accuracies) - 5), min(100, max(accuracies) + 5))
    
    # Add value labels on points
    for i, (snr, acc) in enumerate(zip(snr_values, accuracies)):
        plt.annotate(f'{acc:.1f}%', (snr, acc), 
                    textcoords="offset points", xytext=(0,10), 
                    ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'\nSNR test results saved to {save_path}')
    plt.close()
    
    # Print summary
    print(f'\n{"="*60}')
    print(f'SNR Test Summary:')
    print(f'{"="*60}')
    print(f'Best SNR: {snr_values[np.argmax(accuracies)]} dB (Accuracy: {max(accuracies):.2f}%)')
    print(f'Worst SNR: {snr_values[np.argmin(accuracies)]} dB (Accuracy: {min(accuracies):.2f}%)')
    print(f'Average Accuracy: {np.mean(accuracies):.2f}%')
    print(f'{"="*60}\n')
    
    return snr_values, accuracies


def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load data
    preamble, labels, csi, snr, cfo = load_dataset_wifi(args.data_path, legacy_preamble_only=True)

    num_classes = len(np.unique(labels))

    # Split data: train/val/test
    x_train, x_test, y_train, y_test = train_test_split(
        preamble, labels, test_size=0.1, random_state=42, stratify=labels
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    # Create datasets with augmentation for training
    train_dataset = SupervisedDataset(x_train, y_train, augment=True, noise_db_range=(20, 50))
    val_dataset = SupervisedDataset(x_val, y_val, augment=True)
    test_dataset = SupervisedDataset(x_test, y_test, augment=False)

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Initialize model
    model = SimpleCNN(num_classes=num_classes).to(device)
    print(f"\nModel architecture:")
    print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    # optimizer = optim.RMSprop(model.parameters(), lr=args.lr)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20, verbose=True)

    # Training loop with early stopping
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    print(f"\nStarting training for {args.epochs} epochs...")
    
    # Main training loop with tqdm
    epoch_pbar = tqdm(range(args.epochs), desc='Training Progress', ncols=150)
    
    for epoch in epoch_pbar:
        # Train
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device, epoch)
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Record metrics
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        # Update main progress bar
        epoch_pbar.set_postfix({
            'TrL': f'{train_loss:.4f}',
            'TrA': f'{train_acc:.2f}%',
            'VaL': f'{val_loss:.4f}',
            'VaA': f'{val_acc:.2f}%',
            'BestL': f'{best_val_loss:.4f}',
            'BestA': f'{best_val_acc:.2f}%',
            'LR': f'{optimizer.param_groups[0]["lr"]:.6f}'
        })
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), args.save_path)
            epoch_pbar.write(f'✓ Epoch {epoch+1}: Best model saved (Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.2f}%)')
        else:
            patience_counter += 1
            if patience_counter % 10 == 0:  # Print every 10 epochs
                epoch_pbar.write(f'Epoch {epoch+1}: Patience {patience_counter}/{args.patience}')
            
        if patience_counter >= args.patience:
            epoch_pbar.write(f'\nEarly stopping triggered at epoch {epoch+1}')
            break
    
    epoch_pbar.close()

    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Accuracy')
    plt.plot(val_accs, label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title('Training and Validation Accuracy')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print('\nTraining history saved to training_history.png')
    plt.close()

    # Load best model and evaluate on test set
    print(f'\nLoading best model from {args.save_path}...')
    model.load_state_dict(torch.load(args.save_path))
    
    # Test and plot confusion matrix
    test_acc, cm = test_and_plot_confusion_matrix(model, test_loader, device, num_classes)
    
    # Test with different SNR levels (0 dB to 40 dB)
    test_with_different_snr(
        model, x_test, y_test, device, 
        snr_range=(0, 40), 
        snr_step=5, 
        batch_size=args.batch_size,
        save_path='snr_test_results.png'
    )
    
    print(f'\n{"="*50}')
    print(f'Training completed!')
    print(f'Best validation loss: {best_val_loss:.4f}')
    print(f'Best validation accuracy: {best_val_acc:.2f}%')
    print(f'Final test accuracy: {test_acc:.2f}%')
    print(f'{"="*50}')


if __name__ == "__main__":
    main()