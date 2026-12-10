#!/usr/bin/env python
# coding: utf-8


import re
import string
import torch
from torch import clamp
from transformers import AutoTokenizer, AutoModel

from sklearn.metrics.pairwise import cosine_similarity
import nltk
nltk.download('punkt')
import pandas as pd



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



sum_filename="news\\detik_summarized.csv"



sum_news=pd.read_csv(sum_filename)

target_file="detik_result_q1_2022.csv"
try:
    vaa_suggestion_score=pd.read_csv(target_file)
except FileNotFoundError:
    vaa_suggestion_score=pd.DataFrame(columns=["sum_news", "Q1_2022"])


def similarity_assessment(type,compared_file):
    #open vaa data
    with open((type+'\\'+compared_file+".txt"), 'r') as file:
        vaa = file.read()
    sentences = nltk.sent_tokenize(vaa)
    column_index = vaa_suggestion_score.columns.get_loc(str(compared_file))
    print(column_index)
    nan_indices = vaa_suggestion_score[compared_file].index[vaa_suggestion_score[compared_file].isnull()].tolist()

    if nan_indices:
        first_nan_index = nan_indices[0]
        print("First NaN index:", first_nan_index)
    else:
        first_nan_index = vaa_suggestion_score.shape[0]
        print("No NaN values found in the column.")
    for x in range (first_nan_index,sum_news.shape[0]):
        #copy summarized news
        vaa_suggestion_score.at[x,'sum_news']=sum_news.iloc[x,2] #it's done
        #compare news and vaa data 
        similarity_score_array=[]
        for vaa_sentence in sentences:
            similarity_score = model.predict(vaa_suggestion_score.iloc[x,0], vaa_sentence)
            #store the similarity score in an array
            similarity_score_array.append(similarity_score)
        vaa_suggestion_score.iloc[x,column_index] = str(similarity_score_array)
        print(str(x+1)+"/"+str(sum_news.shape[0]))
        if(x % 100==99):
            vaa_suggestion_score.to_csv(target_file, index=False)


similarity_assessment("vaa","Q1_2022") #at home
vaa_suggestion_score.to_csv(target_file, index=False)
