"""The Real-World Problem
Imagine you're a wine scientist. You test a wine sample in a lab and get these 13 chemical measurements:
Question: Which of the 3 wine varieties does this belong to?
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset , DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import math

df = pd.read_csv('wine.csv')
x = df.drop('Wine',axis=1).values.astype(np.float32) #remove wine column so only features 
y = (df['Wine'].values-1).astype(np.int64) #1,2,3 -->0,1,2 sincepytorch takes index 0 initially

"""np.set_printoptions(threshold=np.inf)
print(x)
print(y)  """ 

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=123)
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train) #Mean and stdv of training data is used to transform
x_test = scaler.transform(x_test) #Mean and stdv of training data is used to transform so that no data leakage to model

#print(f'train samples:{x_train},test samples :{x_test}')

class WineData(Dataset):
    def __init__(self,x,y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        #print(self.x)
        #print(self.y)

    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, index):
        return self.x[index],self.y[index]
    
    
#dataset = WineData(x,y)
#dataset[i] : means self.x[i], self.y[i] so print(dataset[0][1]) gives label
train_dataset = WineData(x_train,y_train)
test_dataset = WineData(x_test,y_test)

#print(train_dataset[120])

train_loader = DataLoader(dataset=train_dataset,batch_size=4,shuffle=False)
test_loader = DataLoader(dataset=test_dataset,batch_size=4,shuffle=False)


#Neural Network Model:

class WineNet(nn.Module):
    def __init__(self):
        super(WineNet,self).__init__()
        self.fc1 = nn.Linear(13,32) #13 feature to 32 neurons
        self.fc2 = nn.Linear(32,16) #compress 32 neuron to 16 to just keep strong info and reduce unnecesary and repeated info
        self.fc3 = nn.Linear(16,3)
        self.relu = nn.ReLU()

    def forward(self,x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
model = WineNet()
print(f"\nModel architecture:\n{model}")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(),lr=0.01)

#Training:
num_of_epoch = 100
total_sample = len(train_dataset) # 142
num_of_itn = math.ceil(total_sample/4) #142/4 = 36

#Peek at first batch

"""dataiter = iter(train_loader)
features , labels = next(dataiter)
print(f"\nFirst batch — features: {features.shape}, labels: {labels.shape})"""
    
for epoch in range(num_of_epoch):
    model.train()
    running_loss = 0.0 #average loss per epoch

    for i,(input,labels) in enumerate(train_loader):

        #Forward pass
        outputs = model(input)
        loss = criterion(outputs,labels)

        #backward pass
        optimizer.zero_grad() #Clear old gradients
        loss.backward()  #Compute gradients
        optimizer.step()

        running_loss += loss.item()

        #Print every 10 steps for training batches
        if (i + 1) % 5 == 0:
           print(f'Epoch: {epoch+1}/{num_of_epoch}, '
                  f'Step {i+1}/{num_of_itn} | '
                  f'Inputs {input.shape} | '
                  f'Labels {labels.shape} | '
                  f'Loss: {loss.item():.4f}')

    

    if (epoch + 1) % 10 == 0:
        avg_loss = running_loss / num_of_itn
        print(f'\n>>> Epoch [{epoch+1}/{num_of_epoch}] avg loss: {avg_loss:.4f}\n')
#Evaluate
model.eval()
with torch.no_grad():
    correct = 0
    total = 0

    for inputs, labels in test_loader:
        outputs = model(inputs)
        predicted = torch.argmax(outputs,dim=1)
        total +=labels.size(0)
        correct +=(predicted==labels).sum().item()

    accuracy = 100*correct/total
    print(f'\nTest Accuracy: {accuracy:.2f}%')
    print(f'Correct: {correct}/{total}')

class_name = ['Class 1', 'Class 2', 'Class 3'] 
sample = torch.tensor(x_test[0]).unsqueeze(0)
model.eval()
with torch.no_grad():
    output = model  (sample)
    pred = torch.argmax(output, dim=1).item()
    print(f'\nSample prediction : {class_name[pred]}')
    print(f'Actual label : {class_name[int(y_test[0])]}')


