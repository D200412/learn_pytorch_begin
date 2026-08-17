from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from PIL import Image
# python的用法 --> tensor数据类型
# 通过 transforms.toTensor 去解决两个问题
# 1. transforms该如何使用（python）
# 2. 为什么我们需要 Tensor 数据类型


# 绝对路径 E:\dfh\Projects\learn_pytorch_begin\dataset_ants_bees_ants_bees\train\ants_image\0013035.jpg
# 相对路径 dataset_ants_bees_ants_bees/train/ants_image/0013035.jpg
img_path = "dataset_ants_bees/train/ants_image/0013035.jpg"
img = Image.open(img_path)
# print(img)

writer = SummaryWriter("logs")

# 1. transforms该如何使用（python）
tensor_trans = transforms.ToTensor()
tensor_img = tensor_trans(img)
# print(tensor_img)

writer.add_image("Tensor_img",tensor_img)

writer.close()
