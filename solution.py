import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
import pandas as pd
import numpy as np
import torch
import csv
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification, 
    TrainingArguments, 
    Trainer, 
    DataCollatorForTokenClassification
)
from seqeval.metrics import f1_score


MODEL_NAME = "DeepPavlov/rubert-base-cased"
MAX_LENGTH = 512
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 2
EPOCHS = 3
LEARNING_RATE = 2e-5

# Классы NER
id2label = {0: "O", 1: "B-PRICE", 2: "I-PRICE"}
label2id = {"O": 0, "B-PRICE": 1, "I-PRICE": 2}

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.add_special_tokens({"additional_special_tokens": ["[BUYER]", "[SELLER]"]})


def format_payload(payload_str):#расстановка токенов роли
    try:
        messages = json.loads(payload_str)
        new_s = ""
        for msg in messages:
            role = "[SELLER]" if msg["side"] else "[BUYER]"
            new_s += f"{role} {msg['text']} "
        return new_s.strip()
    except Exception:
        return ""

def tokenize_and_align(examples):#разметка train
    tokenized_inputs = tokenizer(
        examples["payload_text"], 
        truncation=True, 
        max_length=MAX_LENGTH, 
        padding=False,
        return_offsets_mapping=True
    )
    
    labels_batch = []
    for i, target in enumerate(examples["target"]):
        text = examples["payload_text"][i]
        labels = [0] * len(tokenized_inputs["input_ids"][i])
        
        if target != "NONE" and pd.notna(target):
            start_idx = text.find(str(target))
            if start_idx != -1:
                end_idx = start_idx + len(str(target))
                b_set = False
                for j, (start, end) in enumerate(tokenized_inputs["offset_mapping"][i]):
                    if start == end == 0: continue
                    
                    if start >= start_idx and end <= end_idx:
                        if not b_set:
                            labels[j] = 1
                            b_set = True
                        else:
                            labels[j] = 2
                    elif start < end_idx and end > start_idx:
                        if not b_set:
                            labels[j] = 1
                            b_set = True
                        else:
                            labels[j] = 2
        labels_batch.append(labels)
        
    tokenized_inputs["labels"] = labels_batch
    tokenized_inputs.pop("offset_mapping") 
    return tokenized_inputs


train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("val.csv")
test_df = pd.read_csv("test.csv")

for df in [train_df, val_df, test_df]:
    df["payload_text"] = df["payload"].apply(format_payload)

train_dataset = Dataset.from_pandas(train_df[["payload_text", "target"]])
val_dataset = Dataset.from_pandas(val_df[["payload_text", "target"]])
test_dataset = Dataset.from_pandas(test_df[["payload_text"]])


train_dataset = train_dataset.map(tokenize_and_align, batched=True, remove_columns=["payload_text", "target"])
val_dataset = val_dataset.map(tokenize_and_align, batched=True, remove_columns=["payload_text", "target"])


def compute_metrics(p):#подсчет f1-метрики
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)
    true_predictions = [[id2label[p] for (p, l) in zip(prediction, label) if l != -100] for prediction, label in zip(predictions, labels)]
    true_labels = [[id2label[l] for (p, l) in zip(prediction, label) if l != -100] for prediction, label in zip(predictions, labels)]
    return {"f1": f1_score(true_labels, true_predictions)}


model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME, num_labels=3, id2label=id2label, label2id=label2id
)
model.resize_token_embeddings(len(tokenizer))
model.gradient_checkpointing_enable() # Экономия памяти

training_args = TrainingArguments(
    output_dir="./bert_price_model",
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    fp16=torch.cuda.is_available(), 
    gradient_checkpointing=True,
)

data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

#дообучение
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)


trainer.train()

#ну тут вроде понятно что происходит)
def predict_price(text, model, tokenizer):
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, 
        max_length=MAX_LENGTH, return_offsets_mapping=True
    )
    offsets = inputs.pop("offset_mapping")[0]
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    predictions = torch.argmax(outputs.logits, dim=-1)[0].tolist()
    
    spans = []
    current_span = None
    
    for i, pred in enumerate(predictions):
        start, end = offsets[i]
        if start == end == 0: continue
        
        if pred == 1: # B-PRICE
            if current_span is not None:
                spans.append(current_span)
            current_span = [start, end]
            
        elif pred == 2: # I-PRICE
            if current_span is not None:
                current_span[1] = end
            else:
                current_span = [start, end]
                
        else: # O
            if current_span is not None:
                spans.append(current_span)
                current_span = None
                
    if current_span is not None:
        spans.append(current_span)
        
    if not spans:
        return "NONE"
        
    start_char, end_char = spans[-1]
    return text[start_char:end_char].strip()

answers = []
for idx, row in test_df.iterrows():
    predicted_price = predict_price(row["payload_text"], model, tokenizer)
    answers.append({"chat_id": str(row["chat_id"]), "target_price": predicted_price})

answer_df = pd.DataFrame(answers)
answer_df.to_csv("/kaggle/working/answer.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
