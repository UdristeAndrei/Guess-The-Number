#Properties
ROOT = "./data/"
BATCH_SIZE = 32
SHUFFLE = True
NUM_WORKERS = 4
NORMALIZE = True
VALIDATION_SPLIT = 0.2
SEED = 42
DROP_LAST = False

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

#------------------------------------------------------------------------------
# Pytorch DataLoader Setup
#------------------------------------------------------------------------------
import torch
import os
from torchvision import datasets
from torch.utils.data import random_split
from torchvision import transforms

def _torch_transforms(normalize=NORMALIZE, mean=MNIST_MEAN, std=MNIST_STD) -> transforms.Compose:
    transform_list = [transforms.ToTensor()]
    if normalize:
        transform_list.append(transforms.Normalize((mean,), (std,)))
    return transforms.Compose(transform_list)


def get_dataset_PyTorch(root=ROOT, train=True, transform=None, download=True) -> datasets.MNIST:
    os.makedirs(root, exist_ok=True)

    if transform is None:
        transform = _torch_transforms()
    dataset = datasets.MNIST(root=root, train=train, download=download, transform=transform)
    return dataset


def get_dataloader_PyTorch(batch_size=BATCH_SIZE, shuffle=SHUFFLE, num_workers=NUM_WORKERS,
                   drop_last=DROP_LAST, validation_split=VALIDATION_SPLIT, seed=SEED, cuda=False) -> tuple:
    
    # Load the test and train datasets
    train_dataset = get_dataset_PyTorch(train=True, transform=_torch_transforms())
    test_dataset = get_dataset_PyTorch(train=False, transform=_torch_transforms())

    # Split the train dataset into train and validation sets
    val_dataset = None
    if validation_split and validation_split > 0.0:
        total = len(train_dataset)
        val_size = int(total * validation_split)
        train_size = total - val_size
        train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(seed))

    # Check for CUDA
    pin_memory = True if cuda and torch.cuda.is_available() else False

    # Create DataLoaders
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle,
                                               num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                                              num_workers=num_workers, pin_memory=pin_memory, drop_last=False)
    if val_dataset is not None:
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                                 num_workers=num_workers, pin_memory=pin_memory, drop_last=False)
        
    return train_loader, val_loader, test_loader


#------------------------------------------------------------------------------
# TensorFlow DataLoader Setup
#------------------------------------------------------------------------------
import keras
import tensorflow as tf
MAX_PIXEL_VALUE = 255.0

TF_ENABLE_ONEDNN_OPTS=0


def get_dataset_TF(root=ROOT, train=True, normalize=NORMALIZE) -> tf.data.Dataset:

    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    x, y = (x_train, y_train) if train else (x_test, y_test)

    x = x.astype('float32') / MAX_PIXEL_VALUE
    if normalize:
        x = (x - MNIST_MEAN) / MNIST_STD

    dataset = tf.data.Dataset.from_tensor_slices((x, y))
    return dataset


def get_dataloader_TF(batch_size=BATCH_SIZE, shuffle=SHUFFLE, validation_split=VALIDATION_SPLIT, seed=SEED,
                      normalize=NORMALIZE) -> tuple:
    
    # Load datasets
    train_dataset = get_dataset_TF(train=True, normalize=normalize)
    test_dataset = get_dataset_TF(train=False, normalize=normalize)

    # Split train dataset into train and validation sets
    val_dataset = None
    if validation_split and validation_split > 0.0:
        total = len(list(train_dataset))
        val_size = int(total * validation_split)

        val_dataset = train_dataset.take(val_size)
        train_dataset = train_dataset.skip(val_size)

    # Prepare DataLoaders
    if shuffle:
        train_dataset = train_dataset.shuffle(len(train_dataset), seed=seed)

    train_loader = train_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    test_loader = test_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    if val_dataset is not None:
        val_loader = val_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    return train_loader, val_loader, test_loader


#------------------------------------------------------------------------------
# DataLoader self-implementation 
#------------------------------------------------------------------------------
import numpy as np

def generate_custom_dataset(dataset: datasets.MNIST, batch_size=BATCH_SIZE) -> list:
    images, labels = [], []
    dataset_size = len(dataset)

    for i in range(0, dataset_size, batch_size):
        batch_image = [dataset[j][0].numpy() for j in range(i, min(i + batch_size, dataset_size))]
        batch_label = [dataset[j][1] for j in range(i, min(i + batch_size, dataset_size))]
        
        if len(batch_image) < batch_size:
            break  # Drop last incomplete batch
    
        images.append(np.array(batch_image))
        labels.append(np.array(batch_label))

    images = np.array(images)
    labels = np.array(labels)
    
    # Squeeze if batch_size is 1
    if batch_size == 1: 
        images = images.squeeze(axis=1)
        labels = labels.squeeze(axis=1)

    print(images.shape, labels.shape)
    return images, labels

def get_datasets_selfImplementation(batch_size=BATCH_SIZE, validation_split=VALIDATION_SPLIT) -> tuple:
    
    # Load the test and train datasets
    train_dataset = get_dataset_PyTorch(train=True, transform=_torch_transforms())
    test_dataset = get_dataset_PyTorch(train=False, transform=_torch_transforms())

    # Split the train dataset into train and validation sets
    val_dataset = None
    if validation_split and validation_split > 0.0:
        total = len(train_dataset)
        val_size = int(total * validation_split)
        train_size = total - val_size
        train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(SEED))

    # Create custom datasets
    (train_images, train_labels) = generate_custom_dataset(train_dataset, batch_size=batch_size)
    (test_images, test_labels) = generate_custom_dataset(test_dataset, batch_size=batch_size)
    if val_dataset is not None:
        (val_images, val_labels) = generate_custom_dataset(val_dataset, batch_size=batch_size)

    return (train_images, train_labels), (val_images, val_labels), (test_images, test_labels)




if __name__ == "__main__":
    # # Test PyTorch DataLoader
    # train_loader, val_loader, test_loader = get_dataloader_PyTorch()
    # print("PyTorch DataLoader:")
    # print(f"Train batches: {len(train_loader)}")
    # if val_loader:
    #     print(f"Validation batches: {len(val_loader)}")
    # print(f"Test batches: {len(test_loader)}")

    # # Test TensorFlow DataLoader
    # train_loader_tf, val_loader_tf, test_loader_tf = get_dataloader_TF()
    # print("\nTensorFlow DataLoader:")
    # print(f"Train batches: {len(list(train_loader_tf))}")
    # if val_loader_tf:
    #     print(f"Validation batches: {len(list(val_loader_tf))}")
    # print(f"Test batches: {len(list(test_loader_tf))}")

    # Test Self-implemented DataLoader
    train_data, val_data, test_data = get_datasets_selfImplementation(batch_size=2)
    print("\nSelf-implemented DataLoader:")
    print(f"Train batches: {train_data[0].shape}")
    if val_data:
        print(f"Validation batches: {val_data[0].shape}")
    print(f"Test batches: {test_data[0].shape}")