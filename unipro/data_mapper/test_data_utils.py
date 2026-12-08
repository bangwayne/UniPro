from albumentations import Normalize, Compose
from albumentations.pytorch import ToTensorV2


def build_test_image_transform():
    return Compose([
        Normalize(mean=(0.26, 0.26, 0.26), std=(0.30, 0.30, 0.30), max_pixel_value=255.0),
        ToTensorV2(transpose_mask=True)
    ])


class AlbuTransformWrapper:
    def __init__(self, albu_transform):
        self.albu_transform = albu_transform

    def __call__(self, sample):
        image = sample['image'].numpy().transpose(1, 2, 0).astype('uint8')
        mask = sample['sem_seg'].numpy().astype('uint8')

        augmented = self.albu_transform(image=image, mask=mask)
        sample['image'] = augmented['image']
        sample['sem_seg'] = augmented['mask'].long()
        return sample
