import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import argparse
from torchvision import transforms, datasets
from tqdm import tqdm
from torch.utils.data import DataLoader, random_split
from model_DSSTA import resnet50_DSSTA
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.model_selection import StratifiedKFold

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, logits=False, reduce=True):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.logits = logits
        self.reduce = reduce

    def forward(self, inputs, targets):
        if self.logits:
            BCE_loss = F.cross_entropy(inputs, targets, reduction='none')
        else:
            BCE_loss = F.binary_cross_entropy(inputs, targets.float(), reduce=False)

        alpha = self.alpha[targets]
        pt = torch.exp(-BCE_loss)
        F_loss = alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduce:
            return torch.mean(F_loss)
        else:
            return F_loss

def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    data_transform = {
        "train": transforms.Compose([transforms.Resize((512, 512)),
                                     transforms.RandomHorizontalFlip(),
                                     transforms.RandomRotation(10),
                                     transforms.ToTensor(),
                                     transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]),
        "val": transforms.Compose([transforms.Resize((512, 512)),
                                   transforms.ToTensor(),
                                   transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])}

    Writer = SummaryWriter(args.log + args.version)
    image_path = args.imagepath
    assert os.path.exists(image_path), "{} path does not exist.".format(image_path)
    full_dataset = datasets.ImageFolder(root=image_path)
    dataset_indices = np.arange(len(full_dataset))
    dataset_labels = np.array([full_dataset[i][1] for i in dataset_indices])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_acc_across_folds = 0.0
    best_precision_across_folds = 0.0
    best_recall_across_folds = 0.0
    best_f1_across_folds = 0.0
    best_confusion_matrix_across_folds = None

    for fold, (train_ids, val_ids) in enumerate(skf.split(dataset_indices, dataset_labels)):
        print(f'\nFold {fold + 1}')
        print(f'train_ids length: {len(train_ids)}')
        print(f'val_ids length: {len(val_ids)}')


        assert np.max(train_ids) < len(full_dataset), f"Train index out of range: {np.max(train_ids)}"
        assert np.max(val_ids) < len(full_dataset), f"Val index out of range: {np.max(val_ids)}"

        train_dataset = torch.utils.data.Subset(full_dataset, train_ids)
        valid_dataset = torch.utils.data.Subset(full_dataset, val_ids)

        train_dataset.dataset.transform = data_transform["train"]
        valid_dataset.dataset.transform = data_transform["val"]

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
        validate_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        train_num = len(train_dataset)
        val_num = len(valid_dataset)
        print("using {} images for training, {} images for validation.".format(train_num, val_num))
        train_labels = dataset_labels[train_ids]
        class_counts = np.bincount(train_labels)
        class_weights = 1.0 / class_counts
        class_weights = class_weights / class_weights.sum()
        class_weights = torch.tensor(class_weights).to(device)
        net = resnet50_DSSTA(num_classes=args.num_classes)
        net.to(device)

        loss_function = FocalLoss(alpha=class_weights, gamma=2, logits=True)
        params = [p for p in net.parameters() if p.requires_grad]
        optimizer = optim.Adam(params, lr=0.0001)
        scheduler = StepLR(optimizer, step_size=20, gamma=0.3)

        best_acc = 0.0
        best_precision = 0.0
        best_recall = 0.0
        best_f1 = 0.0
        best_confusion_matrix = None


        for epoch in range(args.epochs):
            net.train()
            running_loss = 0.0
            train_bar = tqdm(train_loader, file=sys.stdout)

            for step, data in enumerate(train_bar):
                images, labels = data
                optimizer.zero_grad()
                logits = net(images.to(device))
                loss = loss_function(logits, labels.to(device))
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                train_bar.desc = "train epoch[{}/{}] loss:{:.3f}".format(epoch + 1, args.epochs, loss)

            # validate
            net.eval()
            acc = 0.0
            predictions = []
            targets = []

            with torch.no_grad():
                val_bar = tqdm(validate_loader, file=sys.stdout)
                for val_data in val_bar:
                    val_images, val_labels = val_data
                    outputs = net(val_images.to(device))
                    predict_y = torch.max(outputs, dim=1)[1]
                    predictions.extend(predict_y.cpu().numpy())
                    targets.extend(val_labels.cpu().numpy())
                    acc += torch.eq(predict_y, val_labels.to(device)).sum().item()

                    val_bar.desc = "valid epoch[{}/{}]".format(epoch + 1, args.epochs)

                val_precision = precision_score(targets, predictions, average='weighted', zero_division=1)
                val_recall = recall_score(targets, predictions, average='weighted', zero_division=1)
                val_f1 = f1_score(targets, predictions, average='weighted', zero_division=1)
                val_confusion_matrix = confusion_matrix(targets, predictions)

                if val_f1 > best_f1:
                    best_f1 = val_f1
                    best_confusion_matrix = val_confusion_matrix

                if val_precision > best_precision:
                    best_precision = val_precision

                if val_recall > best_recall:
                    best_recall = val_recall

            print('[epoch %d] train_loss: %.3f  val_precision: %.3f  val_recall: %.3f  val_f1: %.3f' %
                  (epoch + 1, running_loss / len(train_loader), val_precision, val_recall, val_f1))

            val_accurate = acc / len(validate_loader.dataset)
            print('[epoch %d] train_loss: %.3f  val_accuracy: %.3f' %
                  (epoch + 1, running_loss / len(train_loader), val_accurate))

            if val_accurate > best_acc:
                best_acc = val_accurate

                saved_precision = best_precision
                saved_recall = best_recall
                saved_f1 = best_f1
                saved_confusion_matrix = best_confusion_matrix.copy()
                plt_confusion_matrix = saved_confusion_matrix

                plt.figure(figsize=(10, 8))
                class_names = ['benign', 'malignant']
                heatmap = sns.heatmap(plt_confusion_matrix, annot=True, fmt='d',
                                      xticklabels=class_names, yticklabels=class_names, cmap="YlGnBu")

                heatmap.set_xlabel('Predicted', fontsize=14, weight='bold')
                heatmap.set_ylabel('True', fontsize=14, weight='bold')

                plt.title(f'Fold {fold + 1} Best Confusion Matrix')
                confusion_matrix_path_best = os.path.join(args.log + args.version, f'fold_{fold + 1}_best_confusion_matrix' + args.version + '.png')
                heatmap.figure.savefig(confusion_matrix_path_best)
                plt.close()
                print(f'Fold {fold + 1} best confusion matrix saved to {confusion_matrix_path_best}')

            Writer.add_scalar(f"fold_{fold + 1}_train_loss", running_loss / len(train_loader), epoch)
            Writer.add_scalar(f"fold_{fold + 1}_acc", val_accurate, epoch)
            Writer.add_scalar(f"fold_{fold + 1}_precision", best_precision, epoch)
            Writer.add_scalar(f"fold_{fold + 1}_recall", best_recall, epoch)
            Writer.add_scalar(f"fold_{fold + 1}_f1_score", best_f1, epoch)

            scheduler.step()

        if best_acc > best_acc_across_folds:
            best_acc_across_folds = best_acc
            best_precision_across_folds = saved_precision
            best_recall_across_folds = saved_recall
            best_f1_across_folds = saved_f1
            best_confusion_matrix_across_folds = saved_confusion_matrix.copy()

        print(f'Fold {fold + 1} finished with best accuracy: {best_acc_across_folds}')

    print('Finished all folds')
    print('best_acc_across_folds:%.3f' % best_acc_across_folds)
    print('best_precision_across_folds:%.3f' % best_precision_across_folds)
    print('best_recall_across_folds:%.3f' % best_recall_across_folds)
    print('best_f1_across_folds:%.3f' % best_f1_across_folds)
    print('Best Confusion Matrix Across Folds:')
    print(best_confusion_matrix_across_folds)

    log_dir = args.log + args.version
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    with open(os.path.join(log_dir, 'best_metrics_across_folds.txt'), 'w') as f:
        f.write('Finished Training Across All Folds\n')
        f.write('best_acc_across_folds:%.3f\n' % best_acc_across_folds)
        f.write('best_precision_across_folds:%.3f\n' % best_precision_across_folds)
        f.write('best_recall_across_folds:%.3f\n' % best_recall_across_folds)
        f.write('best_f1_across_folds:%.3f\n' % best_f1_across_folds)
        f.write('Best Confusion Matrix Across Folds:\n')
        f.write(np.array2string(best_confusion_matrix_across_folds, separator=', '))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', type=str, default="BreakHis")
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--log', type=str, default='./log/ResNet50_BreakHis')
    parser.add_argument('--imagepath', type=str, default='./data_BreakHis_kflod/')
    parser.add_argument('--savepath', type=str, default='./weights/BreakHis')
    opt = parser.parse_args()
    main(opt)
