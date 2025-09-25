
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import BertTokenizer, BertModel, get_cosine_schedule_with_warmup
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import joblib

# 1. 모델 및 토크나이저 로딩
tokenizer = BertTokenizer.from_pretrained('bert-base-multilingual-cased')
bertmodel = BertModel.from_pretrained('bert-base-multilingual-cased')


file_path = '/content/한국어_단발성_대화_데이터셋.xlsx'
df = pd.read_excel(file_path)
# 긍정/부정 라벨링
label_map = {"분노": 0, "행복": 1}  # 이진 분류용 라벨 변경

df = df[df['Emotion'].isin(label_map.keys())]
df['Emotion'] = df['Emotion'].map(label_map)
data_list = [[q, label] for q, label in zip(df['Sentence'], df['Emotion'])]

total_data_n = pd.read_table('all_negative_comments.txt', names=['reviews'])
total_data_p = pd.read_table('all_positive_comments.txt', names=['reviews'])

total_data_n["label"] = 0
total_data_p["label"] = 1

total_data = pd.concat([total_data_n, total_data_p], ignore_index=True)

# 리스트 형태로 변환 (reviews → 문장, label → 감정)
additional_list = [[review, label] for review, label in zip(total_data['reviews'], total_data['label'])]

# 기존 data_list에 추가
data_list.extend(additional_list)

train_data, test_data = train_test_split(data_list, test_size=0.3, random_state=42)

import re
from konlpy.tag import Mecab

mecab = Mecab()

def clean_text(text):
    # 1. HTML 태그 제거
    text = BeautifulSoup(text, "html.parser").get_text()

    # 2. CSS 코드 제거 (예: style="..." 또는 <style>...</style> 등)
    text = re.sub(r'<style.*?>.*?</style>', '', text, flags=re.DOTALL)
    text = re.sub(r'style\s*=\s*["\'].*?["\']', '', text, flags=re.DOTALL)

    # 3. 특수문자 제거
    text = re.sub(r'[^\w\s]', '', text)

    # 4. 형태소 분석 후 명사류 제거
    tokens = mecab.pos(text)
    filtered = [word for word, pos in tokens if pos not in ['NNG', 'NNP', 'NP']]  # 일반명사, 고유명사, 대명사

    return ' '.join(filtered)

class BERTDataset(Dataset):
    def __init__(self, dataset, tokenizer, max_len=128):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __getitem__(self, idx):
        text = self.dataset[idx][0]
        label = self.dataset[idx][1]

        # ✅ mecab으로 명사류 제거
        text = clean_text(text)

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            add_special_tokens=True
        )

        input_ids = inputs['input_ids'].squeeze(0)
        attention_mask = inputs['attention_mask'].squeeze(0)
        token_type_ids = inputs['token_type_ids'].squeeze(0)

        return input_ids, attention_mask, token_type_ids, label

    def __len__(self):
        return len(self.dataset)

# 4. 모델 정의
class BERTClassifier(nn.Module):
    def __init__(self, bert, num_classes=7, dr_rate=0.5):
        super().__init__()
        self.bert = bert
        self.dropout = nn.Dropout(p=dr_rate)
        self.classifier = nn.Linear(768, num_classes)

    def forward(self, input_ids, attention_mask, token_type_ids):
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled = output.pooler_output
        out = self.dropout(pooled)
        return self.classifier(out)

# 5. 학습 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_dataset = BERTDataset(train_data, tokenizer)
test_dataset = BERTDataset(test_data, tokenizer)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

model = BERTClassifier(bertmodel).to(device)
optimizer = AdamW(model.parameters(), lr=5e-5)
loss_fn = nn.CrossEntropyLoss()
total_steps = len(train_loader) * 10
scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

from collections import Counter

# 긍정/부정 데이터 전처리 및 토큰 수집
def get_top_tokens(df, label_value, top_n=100):
    # 해당 라벨만 추출 (0=부정, 1=긍정)
    texts = df[df['label'] == label_value]['reviews']

    all_tokens = []
    for text in texts:
        cleaned = clean_text(text)
        tokens = cleaned.split()
        all_tokens.extend(tokens)

    # 토큰별 빈도수 계산
    counter = Counter(all_tokens)
    return counter.most_common(top_n)

from bs4 import BeautifulSoup


# 긍정: label=1
top_positive = get_top_tokens(total_data, label_value=1)
print("긍정 댓글 상위 100개 단어:")
for word, count in top_positive:
    print(f"{word}: {count}")

# 부정: label=0
top_negative = get_top_tokens(total_data, label_value=0)
print("\n부정 댓글 상위 100개 단어:")
for word, count in top_negative:
    print(f"{word}: {count}")

# 6. 학습 루프 (EarlyStopping 포함)
def calc_accuracy(preds, labels):
    _, indices = torch.max(preds, 1)
    return (indices == labels).sum().item() / len(labels)

best_acc = 0
patience, patience_counter = 3, 0

for epoch in range(10):
    model.train()
    total_acc, total_loss = 0, 0
    for input_ids, attn_mask, token_type_ids, labels in tqdm(train_loader):
        input_ids, attn_mask, token_type_ids, labels = input_ids.to(device), attn_mask.to(device), token_type_ids.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(input_ids, attn_mask, token_type_ids)
        loss = loss_fn(outputs, labels)
        acc = calc_accuracy(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
        total_acc += acc
    print(f"[Epoch {epoch+1}] Train Acc: {total_acc/len(train_loader):.4f}, Loss: {total_loss/len(train_loader):.4f}")

    model.eval()
    total_acc = 0
    with torch.no_grad():
        for input_ids, attn_mask, token_type_ids, labels in test_loader:
            input_ids, attn_mask, token_type_ids, labels = input_ids.to(device), attn_mask.to(device), token_type_ids.to(device), labels.to(device)
            outputs = model(input_ids, attn_mask, token_type_ids)
            acc = calc_accuracy(outputs, labels)
            total_acc += acc
    val_acc = total_acc / len(test_loader)
    print(f"[Epoch {epoch+1}] Test Acc: {val_acc:.4f}")

    if val_acc > best_acc:
        best_acc = val_acc
        patience_counter = 0
        torch.save(model.state_dict(), "/content/best_model.pt")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

# 7. 저장
joblib.dump(model, "/content/bert_emotion_model.pkl")
print("모델 저장 완료: bert_emotion_model.pkl")

# 1. 분류할 텍스트 불러오기
with open('/content/comments_single_line.txt', 'r', encoding='utf-8') as f:
    comment_lines = [line.strip() for line in f.readlines() if line.strip()]

# 2. 토큰화 및 DataLoader 구성
class PredictDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=64):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __getitem__(self, idx):
        enc = self.tokenizer(self.texts[idx], padding='max_length', truncation=True, max_length=self.max_len, return_tensors='pt')
        return enc['input_ids'].squeeze(0), enc['attention_mask'].squeeze(0), enc['token_type_ids'].squeeze(0)

    def __len__(self):
        return len(self.texts)

predict_dataset = PredictDataset(comment_lines, tokenizer)
predict_loader = DataLoader(predict_dataset, batch_size=32)

# 3. 모델 로드 및 예측
model.load_state_dict(torch.load("/content/best_model.pt", map_location=device))
model.eval()

predictions = []
with torch.no_grad():
    for input_ids, attn_mask, token_type_ids in predict_loader:
        input_ids, attn_mask, token_type_ids = input_ids.to(device), attn_mask.to(device), token_type_ids.to(device)
        outputs = model(input_ids, attn_mask, token_type_ids)
        preds = torch.argmax(outputs, dim=1)
        predictions.extend(preds.cpu().tolist())

# 4. 결과 저장
results_df = pd.DataFrame({
    'comment': comment_lines,
    'label': predictions,
    'sentiment': ['부정' if label == 0 else '긍정' for label in predictions]
})

# 확인
print(results_df.head())

# 저장
results_df.to_csv('/content/predicted_comments.csv', index=False, encoding='utf-8-sig')
print("예측 결과 저장 완료: predicted_comments.csv")



import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score
from transformers import get_cosine_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm
from bs4 import BeautifulSoup
import re
from konlpy.tag import Mecab
import matplotlib.pyplot as plt
# from kobert_tokenizer import KoBERTTokenizer
from transformers import AutoTokenizer
from transformers import BertModel, BertPreTrainedModel

# 데이터 로딩
file_path = '/content/한국어_단발성_대화_데이터셋.xlsx'
df = pd.read_excel(file_path)

label_map = {"분노": 0, "행복": 1}
df = df[df['Emotion'].isin(label_map.keys())]
df['label'] = df['Emotion'].map(label_map)

# undersample df
df_neg = df[df['label'] == 0]
df_pos = df[df['label'] == 1].sample(n=len(df_neg), random_state=42)
df = pd.concat([df_neg, df_pos])

# 정제 및 토큰화
mecab = Mecab()
stopwords = ["하다", "되다", "있다", "이다"]

def clean_text(text):
    text = BeautifulSoup(text, "html.parser").get_text()
    text = re.sub("[^가-힣ㄱ-ㅎㅏ-ㅣa-zA-Z0-9\s]", "", text)
    return text.strip()

def tokenize(text):
    tokens = mecab.pos(text)
    allowed_pos = ['NNG', 'VV', 'VA']
    return " ".join([word for word, tag in tokens if tag in allowed_pos and word not in stopwords])

df['Sentence'] = df['Sentence'].apply(clean_text).apply(tokenize)

# 댓글 데이터 로딩 및 처리
neg = pd.read_table('all_negative_comments.txt', names=['reviews'])
pos = pd.read_table('all_positive_comments.txt', names=['reviews'])
neg['label'] = 0
pos['label'] = 1
neg['reviews'] = neg['reviews'].apply(clean_text).apply(tokenize)
pos['reviews'] = pos['reviews'].apply(clean_text).apply(tokenize)
pos_sampled = pos.sample(n=len(neg), random_state=42)
total_balanced = pd.concat([neg, pos_sampled])

data_df = pd.concat([
    df[['Sentence', 'label']].rename(columns={'Sentence': 'text'}),
    total_balanced.rename(columns={'reviews': 'text'})
])
data_df = data_df[data_df['text'].str.strip() != ""]

train_data, val_data = train_test_split(data_df, test_size=0.2, stratify=data_df['label'], random_state=42)

# KoBERT Tokenizer 및 모델 정의
tokenizer = AutoTokenizer.from_pretrained('monologg/kobert', trust_remote_code=True)


class BERTDataset(Dataset):
    def __init__(self, data, tokenizer, max_len):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data.iloc[idx]['text']
        label = self.data.iloc[idx]['label']
        enc = self.tokenizer(text, truncation=True, padding='max_length', max_length=self.max_len, return_tensors="pt")
        return {
            'input_ids': enc['input_ids'].squeeze(),
            'attention_mask': enc['attention_mask'].squeeze(),
            'token_type_ids': enc['token_type_ids'].squeeze(),
            'label': torch.tensor(label, dtype=torch.long)
        }

train_dataset = BERTDataset(train_data, tokenizer, 64)
val_dataset = BERTDataset(val_data, tokenizer, 64)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)

# 커스텀 분류 모델 (Dropout 추가)
class CustomBERTClassifier(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.init_weights()

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        return self.classifier(pooled_output)

from transformers import BertConfig
config = BertConfig.from_pretrained('monologg/kobert', num_labels=2)
model = CustomBERTClassifier.from_pretrained('monologg/kobert', config=config)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = AdamW(model.parameters(), lr=5e-5)
total_steps = len(train_loader) * 10
scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=total_steps)

# 학습 루프 (f1-score 기반 EarlyStopping)
best_f1 = 0
patience = 5
trigger_times = 0
train_acc_list = []
val_acc_list = []

for epoch in range(100):
    model.train()
    total, correct = 0, 0
    for batch in tqdm(train_loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        token_type_ids = batch['token_type_ids'].to(device)
        labels = batch['label'].to(device)

        outputs = model(input_ids, attention_mask, token_type_ids)
        loss = loss_fn(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total
    train_acc_list.append(train_acc)

    model.eval()
    val_preds, val_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch['token_type_ids'].to(device)
            labels = batch['label'].to(device)

            outputs = model(input_ids, attention_mask, token_type_ids)
            preds = torch.argmax(outputs, dim=1)
            val_preds.extend(preds.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

    acc = np.mean(np.array(val_preds) == np.array(val_labels))
    val_acc_list.append(acc)
    f1 = f1_score(val_labels, val_preds, average='macro')

    print(f"\nEpoch {epoch+1}/100\nTrain Acc: {train_acc:.4f} | Val Acc: {acc:.4f} | F1: {f1:.4f}")
    print(classification_report(val_labels, val_preds, target_names=['부정', '긍정']))

    if f1 > best_f1:
        best_f1 = f1
        trigger_times = 0
        torch.save(model.state_dict(), "best_kobert_model_2.pt")
    else:
        trigger_times += 1
        if trigger_times >= patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

# ConfusionMatrixDisplay.from_predictions(val_labels, val_preds, display_labels=['부정', '긍정']).plot()
# plt.show()

# plt.plot(train_acc_list, label='Train Accuracy')
# plt.plot(val_acc_list, label='Validation Accuracy')
# plt.xlabel('Epoch')
# plt.ylabel('Accuracy')
# plt.title('Train vs Validation Accuracy')
# plt.legend()
# plt.grid(True)
# plt.show()