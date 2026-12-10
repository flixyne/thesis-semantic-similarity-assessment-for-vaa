import re
import codecs
import string
import torch
from torch import clamp
from transformers import AutoTokenizer, AutoModel

from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import nltk
nltk.download('punkt')

class TokenSimilarity:  

    
    def load_pretrained(self, from_pretrained:str="indobenchmark/indobert-base-p2"):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print('Using device:', device)
        self.tokenizer = AutoTokenizer.from_pretrained(from_pretrained)
        self.model = AutoModel.from_pretrained(from_pretrained).to(device)
        
    def __cleaning(self, text:str):
        # clear punctuations
        text = text.translate(str.maketrans('', '', string.punctuation))

        # clear multiple spaces
        text = re.sub(r'/s+', ' ', text).strip()

        return text
        
    def __process(self, first_token:str, second_token:str):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        inputs = self.tokenizer([first_token, second_token],
                                max_length=self.max_length,
                                truncation=self.truncation,
                                padding=self.padding,
                                return_tensors='pt').to(device)

        attention = inputs.attention_mask

        outputs = self.model(**inputs)

        # get the weights from the last layer as embeddings
        embeddings = outputs[0] # when used in older transformers version
        # embeddings = outputs.last_hidden_state # when used in newer one

        # add more dimension then expand tensor
        # to match embeddings shape by duplicating its values by rows
        mask = attention.unsqueeze(-1).expand(embeddings.shape).float()

        masked_embeddings = embeddings * mask
        
        # MEAN POOLING FOR 2ND DIMENSION
        # first, get sums by 2nd dimension
        # second, get counts of 2nd dimension
        # third, calculate the mean, i.e. sums/counts
        summed = masked_embeddings.sum(1)
        counts = clamp(mask.sum(1), min=1e-9)
        mean_pooled = summed/counts

        # return mean pooling as numpy array
        return mean_pooled.cpu().detach().numpy()
        
    def predict(self, first_token:str, second_token:str,
                return_as_embeddings:bool=False, max_length:int=512,
                truncation:bool=True, padding:str="max_length"):
        self.max_length = max_length
        self.truncation = truncation
        self.padding = padding

        first_token = self.__cleaning(first_token)
        second_token = self.__cleaning(second_token)

        mean_pooled_arr = self.__process(first_token, second_token)
        if return_as_embeddings:
            return mean_pooled_arr

        # calculate similarity
        similarity = cosine_similarity([mean_pooled_arr[0]], [mean_pooled_arr[1]])

        return similarity
 
model = TokenSimilarity()
model.load_pretrained('indobenchmark/indobert-base-p2')


df_news=pd.read_csv("news//tempo_summarized.csv")

df_q1=pd.read_csv("tempo_Q1_2022_result.csv")
df_q1 = df_q1.drop('0', axis=1)
print(df_q1.columns[-1])
df_q1 = df_q1.drop('Statement 41', axis=1)
for i in range(df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\Gerindra.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//Gerindra//Q1_2022//Gerindra_Q1_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\PAN.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//PAN//Q1_2022//PAN_Q1_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\PKB.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//PKB//Q1_2022//PKB_Q1_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\Buruh.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//Buruh//Q1_2022//Buruh_Q1_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

#------------------------------------------------------Q1_2022 over
df_q1=pd.read_csv("tempo_Q2_2022_result.csv")
df_q1 = df_q1.drop('0', axis=1)



for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\Gerindra.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//Gerindra//Q2_2022//Gerindra_Q2_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\PAN.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//PAN//Q2_2022//PAN_Q2_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\PKB.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//PKB//Q2_2022//PKB_Q2_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\Buruh.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//Buruh//Q2_2022//Buruh_Q2_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

 #-------------------------------------------------------------Q2 2022 Over
df_q1=pd.read_csv("tempo_Q3_2022_result.csv")
df_q1 = df_q1.drop('0', axis=1)


for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\Gerindra.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//Gerindra//Q3_2022//Gerindra_Q3_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\PAN.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//PAN//Q3_2022//PAN_Q3_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\PKB.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//PKB//Q3_2022//PKB_Q3_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\Buruh.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//Buruh//Q3_2022//Buruh_Q3_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)
#-------------------------------------------------------------Q3 over

df_q1=pd.read_csv("tempo_Q4_2022_result.csv")
df_q1 = df_q1.drop('0', axis=1)



for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\Gerindra.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//Gerindra//Q4_2022//Gerindra_Q4_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\PAN.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//PAN//Q4_2022//PAN_Q4_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\PKB.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//PKB//Q4_2022//PKB_Q4_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\Buruh.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//Buruh//Q4_2022//Buruh_Q4_2022_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)
#-----------------------------------------------Q4 2022 done

df_q1=pd.read_csv("tempo_Q1_2023_result.csv")
df_q1 = df_q1.drop('0', axis=1)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\Gerindra.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//Gerindra//Q1_2023//Gerindra_Q1_2023_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\PAN.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//PAN//Q1_2023//PAN_Q1_2023_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\PKB.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//PKB//Q1_2023//PKB_Q1_2023_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)

for i in range(1,df_q1.shape[1]): #get 5 best news for each statement
    top_2_values = df_q1[f"Statement {i+1}"].nlargest(2)
    row_numbers = top_2_values.index.tolist()
    df_news_pm = pd.DataFrame({'Column Name': [row_numbers[0], row_numbers[1]]}) #5 column based on the row
    for j in range(len(row_numbers)):#0,1,2,3,4
        news_sentence=df_news.iloc[row_numbers[j],2]
        with codecs.open('pm\\Buruh.txt', 'r', encoding='utf-8') as file:
            pm = file.read()
        sentences = nltk.sent_tokenize(pm)
        ind=0
        for pm_sentence in sentences:
            score=model.predict(news_sentence,pm_sentence)
            df_news_pm.loc[ind,j]=score
            ind+=1
    filename=f"final//Buruh//Q1_2023//Buruh_Q1_2023_tempo_Statement{i}.csv"
    df_news_pm.to_csv(filename, index=False)