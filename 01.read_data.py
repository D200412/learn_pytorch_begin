from torch.utils.data import Dataset
from PIL import Image
import os

class MyData(Dataset):

    def __init__(self, root_dir, label_dir):
        self.root_dir = root_dir
        self.label_dir = label_dir
        self.path = os.path.join(self.root_dir, self.label_dir) # 连接 root_dir和 label_dir
        self.img_path = os.listdir(self.path) # 获取所以图片的地址

    def __getitem__(self, idx):
        img_name = self.img_path[idx]
        img_item_path = os.path.join(self.root_dir, self.label_dir, img_name)
        img = Image.open(img_item_path) # 获取图片
        label = self.label_dir
        return img, label

    def __len__(self):
        return len(self.img_path) # 数据集有多长

root_dir = "dataset_ants_bees/train"
ants_label_dir = "ants_image"
bees_label_dir = "bees_image"
ants_dataset = MyData(root_dir, ants_label_dir) # 蚂蚁数据集
bees_dataset = MyData(root_dir, bees_label_dir) # 蜜蜂数据集

train_dataset = ants_dataset + bees_dataset # 整体的训练集