#将张量转换为numpy数组
import numpy as np
import torch

# data_tensor=torch.tensor([2,3,4])
#
# #使用张量对象中的numpy函数进行转换
# data_numpy=data_tensor.numpy()
# print(type(data_tensor))
# print(type(data_numpy))
#
# #注意：data_tensor和data_numpy共享内存
# #修改其中的一个，另外一个也会发生变化
# #data_tensor[0]=100
# data_numpy[0]=100
# print(data_tensor)
# print(data_numpy)

# data_tensor=torch.tensor([2,3,4])
#
# #使用张量对象中的numpy函数进行转换，通过copy方法拷贝对象
# data_numpy=data_tensor.numpy().copy()
# print(type(data_tensor))
# print(type(data_numpy))
# #注意：data_tensor and data_numpy not sharing memory now
# #after you alter one of the data, the other one won’t change.
# #data_tensor[0]=100
# data_numpy[0]=100
# print(data_tensor)
# print(data_numpy)

#Numpy数组转换为tensor
data_numpy=np.array([2,3,4])
#将numpy数组转换为张量类型
#1.from_numpy
#2.torch.tensor(nparray)
data_tensor=torch.from_numpy(data_numpy)


#numpy and tensor sharing memory
#data_numpy[0]=100


data_tensor[0]=100
print(data_numpy)
print(data_tensor)


