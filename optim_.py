import re
import torch 
import unicodedata
import numpy as np
import pandas as pd 
import torch.nn as nn 
import torch.nn.functional as F
from functools import partial
from collections import defaultdict
from typing import Dict, Tuple, List, Optional
from torch.cuda.amp import autocast
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_score, recall_score, classification_report


from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, TrainingArguments, Trainer
from transformers.trainer import _is_peft_model
import optuna  
import py_vncorenlp

segmenter = py_vncorenlp.VnCoreNLP(annotators=['wseg'], save_dir='/mnt/hdd/tmg/vncorenlp')
model_selected = 'vinai/phobert-base'
tokenizer = AutoTokenizer.from_pretrained(model_selected)


####################### DATA NORMALIZE ##################################
def load_data(path): 
	dataFrame = pd.read_csv(path)
	label = dataFrame['label']
	encode = LabelEncoder()
	outFrame = pd.DataFrame()
	outFrame['input'] = dataFrame.apply(lambda row: f"Context: {row['context']} [SEP] Question: {row['prompt']} [SEP] Answer: {row['response']}", axis=1)
	outFrame['label'] = encode.fit_transform(label)
	
	return outFrame

def normalize_vietnamese(text): 
	if not isinstance(text, str):
		return text
	text = unicodedata.normalize('NFC', text)
	text = re.sub(r'\s+', ' ', text).strip()
	segmented = segmenter.word_segment(text)
	full = " ".join(segmented)
	return full 

#########################################################################

def sliding_window(text: str, max_length: int=256, stride: int=128): 
	tokens = tokenizer(text, add_special_tokens=False, return_tensors='pt', truncation=False)
	input_ids = tokens['input_ids'].squeeze(0)
	attention_mask = tokens['attention_mask'].squeeze(0)
	
	seq_len = len(input_ids)
	if seq_len <= max_length:
		padded = tokenizer.pad({'input_ids': input_ids, 'attention_mask': attention_mask},
							   max_length=max_length, padding='max_length', return_tensors='pt')
		return [{
			'input_ids': padded['input_ids'].squeeze(0),
			'attention_mask': padded['attention_mask'].squeeze(0)
		}]
	
	chunks = []
	for i in range(0, seq_len, stride):
		start = i
		end = min(i + max_length, seq_len)
		
		chunk_input_ids = input_ids[start:end]
		chunk_attention_mask = attention_mask[start:end]
		
		# Pad chunk_input_ids và chunk_attention_mask đúng cách
		padded = tokenizer.pad({'input_ids': chunk_input_ids, 'attention_mask': chunk_attention_mask},
							   max_length=max_length, padding='max_length', return_tensors='pt')
		
		chunks.append({
			'input_ids': padded['input_ids'].squeeze(0),
			'attention_mask': padded['attention_mask'].squeeze(0)
		})
		
		if end == seq_len:
			break
	
	return chunks

class TextClassificationDataset(Dataset):
	def __init__(self, dataFrame, max_length: int=256, stride: int=128):
		self.max_length = max_length 
		self.stride = stride
		self.chunks = []
		self.labels_list = [] 
		self.original_indices = [] 
		
		for idx, row in dataFrame.iterrows():
			text = row['input']  
			label = row['label']  
			sample_chunks = sliding_window(text, max_length, stride)
			
			for chunk in sample_chunks:
				self.chunks.append(chunk)
				self.labels_list.append(label)
				self.original_indices.append(idx) 

	def __len__(self):
		return len(self.chunks)  
	
	def __getitem__(self, idx): 
		chunk = self.chunks[idx]

		return {
			'input_ids': chunk['input_ids'],
			'attention_mask': chunk['attention_mask'],
			'labels': torch.tensor(self.labels_list[idx], dtype=torch.long)
		}
	
# custom_collate_fn không còn cần vì dùng Trainer với DataCollator

def create_dataset(dataFrame, max_length=256, stride=128, test_size=0.3):
	train_df, test_df = train_test_split(dataFrame, test_size=test_size, random_state=23)
	
	train_dataset = TextClassificationDataset(train_df, max_length, stride)
	test_dataset = TextClassificationDataset(test_df, max_length, stride)

	return train_dataset, test_dataset

def compute_metrics(eval_pred): 

	predictions, labels = aggregate_prediction(eval_dataset, eval_pred, pooling_strategy="mean")

	accuracy = accuracy_score(labels, predictions) 
	f1 = f1_score(labels, predictions, average="macro")
	precision = precision_score(labels, predictions, average="macro")
	recall = recall_score(labels, predictions, average="macro")
	confusion = confusion_matrix(labels, predictions).tolist()
	return {
		"accuracy": accuracy,
		"f1_macro": f1,
		"precision_macro": precision,
		"recall_macro": recall,
		"cm": confusion
	}

def aggregate_prediction(dataset, predictions, pooling_strategy='mean'):
	logits = predictions.predictions
	labels = predictions.label_ids
	original_indices = dataset.original_indices

	group_logits = defaultdict(list)
	group_labels = {}

	for i, ori_idx in enumerate(original_indices): 
		group_logits[ori_idx].append(logits[i])
		group_labels[ori_idx] = labels[i]

	aggregated_preds = []
	true_labels = []

	for orig_idx, chunk_logits in group_logits.items(): 
		if pooling_strategy=='mean': 
			pooled_logits = np.mean(chunk_logits, axis=0)
		elif pooling_strategy=='max':
			pooled_logits = np.max(chunk_logits, axis=0)
		elif pooling_strategy=='attention':
			weights = torch.softmax(torch.tensor(chunk_logits).mean(dim=1), dim=0)
			pooled_logits = np.sum(np.array(chunk_logits) * weights.unsqueeze(1).numpy(), axis=0)
		else:
			raise ValueError("Unsupported pooling strategy")
		
		pred = np.argmax(pooled_logits)
		aggregated_preds.append(pred)
		true_labels.append(group_labels[orig_idx])
	return aggregated_preds, true_labels

#######################################################################

class FocalLoss(torch.nn.Module):
	def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
		super(FocalLoss, self).__init__()
		self.alpha = alpha
		self.gamma = gamma
		self.reduction = reduction

	def forward(self, logits, labels):
		# Giả sử logits là (batch_size, num_classes), labels là (batch_size) cho multi-class
		ce_loss = F.cross_entropy(logits, labels, reduction='none')  # Tính CE cơ bản
		p_t = torch.exp(-ce_loss)  # Xác suất đúng lớp
		focal_loss = self.alpha * (1 - p_t) ** self.gamma * ce_loss
		
		if self.reduction == 'mean':
			return focal_loss.mean()
		elif self.reduction == 'sum':
			return focal_loss.sum()
		return focal_loss

class CustomTrainer(Trainer):
	def __init__(self, alpha = 0.25, gamma = 2.0, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma)  # Khởi tạo Focal Loss

	def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
		"""
		Override để dùng Focal Loss thay vì loss mặc định.
		"""
		if (self.label_smoother is not None or self.compute_loss_func is not None) and "labels" in inputs:
			labels = inputs.pop("labels")
		else:
			labels = None
		if self.model_accepts_loss_kwargs:
			loss_kwargs = {}
			if num_items_in_batch is not None:
				loss_kwargs["num_items_in_batch"] = num_items_in_batch
			inputs = {**inputs, **loss_kwargs}
		
		outputs = model(**inputs)  # Lấy outputs từ model (bao gồm logits)
		
		# Save past state if it exists
		if self.args.past_index >= 0:
			self._past = outputs[self.args.past_index]

		if labels is not None:
			unwrapped_model = self.accelerator.unwrap_model(model)
			if _is_peft_model(unwrapped_model):
				model_name = unwrapped_model.base_model.model._get_name()
			else:
				model_name = unwrapped_model._get_name()
			
			# Thay đổi ở đây: Dùng Focal Loss thay vì label_smoother hoặc loss mặc định
			logits = outputs.logits  # Giả sử model output logits cho classification
			loss = self.focal_loss(logits, labels)  # Tính Focal Loss
			
			# Nếu bạn muốn giữ nguyên một số phần cũ, có thể fallback
			# elif model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
			#     loss = self.label_smoother(outputs, labels, shift_labels=True)
			# else:
			#     loss = self.label_smoother(outputs, labels)
		else:
			if isinstance(outputs, dict) and "loss" not in outputs:
				raise ValueError(
					"The model did not return a loss from the inputs, only the following keys: "
					f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
				)
			loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

		if self.args.average_tokens_across_devices and self.model_accepts_loss_kwargs:
			loss *= self.accelerator.num_processes

		return (loss, outputs) if return_outputs else loss

#######################################################################

def objective(trial):
	learning_rate = trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True)
	batch_size = 8 # trial.suggest_categorical("batch_size", [8])
	epochs = trial.suggest_int("epochs", 5, 7)
	weight_decay = trial.suggest_float("weight_decay", 0.0, 0.1)
	warmup_ratio = trial.suggest_float("warmup_ratio", 0.0, 0.2)
	alpha = trial.suggest_float("alpha", 0.2, 0.5)
	gamma = trial.suggest_float("gamma", 1.2, 3.0)

	# Tạo dataset với max_length và stride từ trial
	train_dataset, eval_dataset = create_dataset(data, test_size=0.3)
	data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

	# Load mô hình mới cho mỗi trial (để tránh tích lũy gradient)
	model = AutoModelForSequenceClassification.from_pretrained(model_selected, num_labels=3)

	training_args = TrainingArguments(
		output_dir=f"./fine_tune{trial.number}",
		num_train_epochs=epochs,
		per_device_train_batch_size=batch_size,
		per_device_eval_batch_size=batch_size,
		learning_rate=learning_rate,
		weight_decay=weight_decay,
		warmup_ratio=warmup_ratio,
		eval_strategy="epoch",
		save_strategy="epoch",
		load_best_model_at_end=True,
		metric_for_best_model="f1_macro",
		greater_is_better=True,
		fp16=True,
		dataloader_num_workers=8,
		optim="adamw_torch",
	)

	trainer = CustomTrainer(
		alpha=alpha,
		gamma=gamma,
		model=model,
		args=training_args,
		train_dataset=train_dataset,
		eval_dataset=eval_dataset,
		compute_metrics=compute_metrics,
		data_collator=data_collator,
	)

	# Huấn luyện
	trainer.train()

	# Lấy metric tốt nhất (f1_macro từ eval)
	eval_result = trainer.evaluate()
	f1_macro = eval_result["eval_f1_macro"]

	return f1_macro  # Tối ưu hóa để maximize f1_macro

def load_and_train_with_optuna(data: pd.DataFrame, n_trials=10, output_dir='./fine_tuned_phobert_customV2'):
	# # Tạo study Optuna
	global eval_dataset
	train_dataset, eval_dataset = create_dataset(data, max_length=256, stride=128, test_size=0.3)

	# study = optuna.create_study(direction="maximize", study_name="phobert_hyperparam_tuning", storage="sqlite:///optuna_phobert2.db", load_if_exists=True)
	# study.optimize(objective, n_trials=n_trials)

	# # In kết quả tốt nhất
	# print("Best trial:")
	# trial = study.best_trial
	# print(f"  Value: {trial.value}")
	# print("  Params: ")
	# for key, value in trial.params.items():
	# 	print(f"    {key}: {value}")

	# Huấn luyện lại với param tốt nhất và lưu mô hình
	best_params = { #trial.params
		'learning_rate': 2.3869358837471813e-05, 
		'batch_size': 8, 
		'epochs': 10, 
		'weight_decay': 0.056152597576824885,
		'warmup_ratio': 0.09147693422567427
	}
	
	data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
	model = AutoModelForSequenceClassification.from_pretrained(model_selected, num_labels=3)

	training_args = TrainingArguments(
		output_dir=output_dir,
		num_train_epochs=best_params["epochs"],
		per_device_train_batch_size= 8, # best_params["batch_size"],
		per_device_eval_batch_size= 8, # best_params["batch_size"],
		learning_rate=best_params["learning_rate"],
		weight_decay=best_params["weight_decay"],
		warmup_ratio=best_params["warmup_ratio"],
		eval_strategy="epoch",
		save_strategy="epoch",
		load_best_model_at_end=True,
		metric_for_best_model="f1_macro",
		greater_is_better=True,
		fp16=True,
		dataloader_num_workers=8,
		optim="adamw_torch",
	)

	trainer = CustomTrainer(
		alpha=best_params["alpha"],
		gamma=best_params["gamma"],
		model=model,
		args=training_args,
		train_dataset=train_dataset,
		eval_dataset=eval_dataset,
		compute_metrics=compute_metrics,
		data_collator=data_collator,
	)

	trainer.train()
	
	trainer.save_model(output_dir)
	tokenizer.save_pretrained(output_dir)
	print(f"Best model saved to {output_dir}")

def inference(model_path, data_norm_path, result_dir="./eval_results"):
	model_path = model_path
	model = AutoModelForSequenceClassification.from_pretrained(model_path)
	tokenizer_loaded = AutoTokenizer.from_pretrained(model_path)
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model.to(device)
	print(f"Model loaded from {model_path} and moved to {device}")

	test_df = pd.read_csv(data_norm_path)
	print(test_df.describe())
	test_dataset = TextClassificationDataset(test_df, max_length=256, stride=128)
	data_collator = DataCollatorWithPadding(tokenizer=tokenizer_loaded)

	eval_args = TrainingArguments(
		output_dir=result_dir,
		per_device_eval_batch_size=8,
		fp16=True,
	)

	trainer = Trainer(
		model=model,
		args=eval_args,
		data_collator=data_collator,
	)

	raw_predictions = trainer.predict(test_dataset)

	final_predictions, true_labels = aggregate_prediction(test_dataset, raw_predictions, pooling_strategy="mean")

	report = classification_report(true_labels, final_predictions)
	accuracy = accuracy_score(true_labels, final_predictions)
	macro_f1 = f1_score(true_labels, final_predictions, average='macro')
	print(f"Test Accuracy: {accuracy:.4f}")
	print(f"Test F1-Score (Macro): {macro_f1:.4f}")
	print("\nClassification Report on Test Set:\n")
	print(report)

def norm_data(data_path, out_file="/mnt/hdd/tmg/norm_data.csv"):
	norm_test = load_data(data_path)
	norm = norm_test.apply(normalize_vietnamese)
	norm.to_csv(out_file)
	return norm

def main_train(data_norm_path):
	global data 
	data = pd.read_csv(data_norm_path)
	load_and_train_with_optuna(data, n_trials=30) 

if __name__ == "__main__": 
	norm = norm_data("/mnt/hdd/tmg/data_test.csv")
	inference("/mnt/hdd/tmg/fine_tuned_phobert_custom2best", "/mnt/hdd/tmg/norm_data.csv")
	# main_train("./norm_data.csv")