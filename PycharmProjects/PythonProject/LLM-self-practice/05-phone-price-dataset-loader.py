import torch
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time

from torchsummary import summary


#构建数据集
def create_dataset():
    #使用pandas读取数据
    data = pd.read_csv('/Users/liuhanyu/Desktop/手机价格预测.csv', engine='python')
    #特征值和目标值
    x,y=data.iloc[:,:-1],data.iloc[:,-1]  #.iloc 是按索引切片：
    #类型转换：特征值，目标值 （转换成张量）
    x=x.astype(np.float32)  #一定是浮点型的 32/64 都可
    y=y.astype(np.int64)
    #数据集划分  将数据随机打乱并按 $80\%$ 训练、$20\%$ 验证的比例切分。 random_state=88 确保每次运行结果一致
    x_trian,x_valid,y_trian,y_valid=train_test_split(x,y,test_size=0.8,random_state=88)
    #构建数据集，转换为pytorch的形式  因为模型只认 PyTorch 的 Tensor，不认 NumPy 的数组。
    #TensorDataset：它把 x 和 y 像拉链一样一一对应地扣在一起。
    #这样后面用 DataLoader 读取时，能保证取出的每一个特征都对应正确的标签。
    train_dataset = TensorDataset(torch.from_numpy(x_trian.values),torch.tensor(y_trian.values))
    valid_dataset = TensorDataset(torch.from_numpy(x_valid.values),torch.tensor(y_valid.values))
    #返回结果
    return train_dataset,valid_dataset,x_trian.shape[1],len(np.unique(y))


class PhonePriceModel(nn.Module):
    def __init__(self,input_dim,output_dim):
        super(PhonePriceModel, self).__init__()
        #    1.第一层：输入为维度为20，输出维度为：128
        self.linear1= nn.Linear(input_dim,128)
        #2.第二层：输入为维度为128，输出维度为256
        self.linear2=nn.Linear(128,256)
        #3.第三层：输入为维度 为256，输出为4
        self.linear3=nn.Linear(256,output_dim)

    def forward(self,x):
        #向前传播过程
        x=torch.relu(self.linear1(x))
        x=torch.relu(self.linear2(x))
        output=self.linear3(x)
        #获取数据结果
        return output



#4.模型训练
def train(train_dataset,input_dim,class_num):
    #固定随机数种子
    torch.manual_seed(0)
    #初始化模型
    model = PhonePriceModel(input_dim,class_num)
    #损失函数
    criterion = nn.CrossEntropyLoss()
    #优化方法
    optimizer=optim.Adam(model.parameters(),lr=0.01)
# 训练轮数
    num_epoch=50

    #遍历每个轮次的数据
    for epoch_idx in range(num_epoch):
        #初始化数据加载器
        dataloader=DataLoader(train_dataset,shuffle=True,batch_size=8)#：把数据分成一小份一小份（Batch）喂给模型。
        #训练时间
        start=time.time()
        #计算损失
        total_loss=0.0
        total_num=1
        #遍历每个batch数据进行处理
        for x,y in dataloader:
            #将数据送入网络中进行预测
            output=model(x)
            #计算损失
            loss=criterion(output,y)
            #梯度归零
            optimizer.zero_grad()
            #反向传播
            loss.backward()
            #参数更新
            optimizer.step()
            #损失计算
            total_num+=1
            total_loss +=loss.item()
        #打印损失变换结果
        print('epoch:%4s loss:%.2f, time: %.2fs' %(epoch_idx +1, total_loss/total_num, time.time()-start))
    #m模型保存
    torch.save(model.state_dict(),'model/phone.pth')


#测试阶段
def test(valid_dataset,input_dim,class_num):
    #加载模型和训练好的数据网络参数
    model=PhonePriceModel(input_dim,class_num)
    model.load_state_dict(torch.load('model/phone.pth'))#把训练好的“记忆”加载进一个空的大脑里。
    #构建加载器
    dataloader=DataLoader(valid_dataset, batch_size=8,shuffle=False)
    #评估测试集
    correct=0
    #遍历测试集中的数据
    for x,y in dataloader:
        #将其送入网络中
        output=model(x)
        #获取类别结果
        y_pred=torch.argmax(output,dim=1)   #arg-》获取索引 argmax是啥？
        #获取预测正确的个数
        correct+=(y_pred==y).sum()

    #求预测精度
    print('accuracy:%.5f'%(correct.item()/len(valid_dataset)))

##获取数据结果
if __name__=='__main__':
     #获取数据
        train_dataset,valid_dataset,input_dim,class_num=create_dataset()
        print("输入特征数：", input_dim)
        print("分类个数：", class_num)

    #模型实例化
        model=PhonePriceModel(input_dim,class_num)
        summary(model,input_size=(input_dim,),batch_size=16)

     #模型训练
        train(train_dataset,input_dim,class_num)

     #模型预测
        test(valid_dataset,input_dim,class_num)
