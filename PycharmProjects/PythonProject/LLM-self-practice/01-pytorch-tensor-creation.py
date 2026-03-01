import torch
import numpy as np
#1.创建张量标量
data=torch.tensor(10)
print(data)
#2.numpy数组，由于data为float64，下面代码也使用该类型
data=np.random.randn(2,3)
data=torch.tensor(data)
print(data)

#3.列表，following code use defult factor type float32
data=[[10.,20.,30.],[40.,50.,60.]]
data=torch.tensor(data)
print(data)

import torch

# 指定数据
a = torch.tensor([[1, 2], [3, 4]])

# 指定形状
b = torch.zeros(2, 2)

print(a)
print(b)


data_n=torch.tensor([3,2])
print(data_n)

data_m=data.type(torch.DoubleTensor)
print(data_m)
