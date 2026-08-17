from sympy.printing import pretty
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from PIL import Image

writer = SummaryWriter("logs")

img_path = "dataset_ants_bees/val/ants/17081114_79b9a27724.jpg"
img_PIL = Image.open(img_path)
img_array = np.array(img_PIL)
# print(img_array.shape) # 查看图片的形状

writer.add_image("train", img_array, 1, dataformats="HWC")

# y = 2x
for i in range(100):
    writer.add_scalar("y=2x", i * 3, i)

writer.close()