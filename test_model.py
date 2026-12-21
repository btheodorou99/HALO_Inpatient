import os  # ADDED
import torch
import pickle
import random
import numpy as np
from tqdm import tqdm
from sklearn import metrics
from model import HALOModel
from config import HALOConfig

# ========== SETUP AND DATA LOADING ==========
SEED = 4
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
config = HALOConfig()
# Create the output folders if they don't exist.
for _d in ['./results/datasets', './results/testing_stats']:
  os.makedirs(_d, exist_ok=True)

local_rank = -1
fp16 = False
if local_rank == -1:
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  n_gpu = torch.cuda.device_count()
else:
  torch.cuda.set_device(local_rank)
  device = torch.device("cuda", local_rank)
  n_gpu = 1
  # Initializes the distributed backend which will take care of sychronizing nodes/GPUs
  torch.distributed.init_process_group(backend='nccl')
if torch.cuda.is_available():
 torch.cuda.manual_seed_all(SEED)

train_ehr_dataset = pickle.load(open('./data/insider/trainDataset.pkl', 'rb'))
test_ehr_dataset = pickle.load(open('./data/insider/testDataset.pkl', 'rb'))
index_to_code = pickle.load(open("./data/insider/indexToCode.pkl", "rb"))
id_to_label = pickle.load(open("./data/insider/idToLabel.pkl", "rb"))

# Ignore tags in the test set that were never seen during training
train_c = set([c for p in train_ehr_dataset for v in p['visits'] for c in v])
test_ehr_dataset = [{'labels': p['labels'], 'visits': [[c for c in v if c in train_c] for v in p['visits']]} for p in test_ehr_dataset]

# ========== HELPER FUNCTIONS ==========
def get_batch(loc, batch_size, mode):
  """
  Pack a slice of records into (batch_size, n_ctx, total_vocab_size) arrays:
  slot 0: [START] | slot 1: labels | slots 2..L+1: daily tags | rest: [END]/[PAD]
  """
  if mode == 'train':
    ehr = train_ehr_dataset[loc:loc+batch_size]
  elif mode == 'valid':
    ehr = val_ehr_dataset[loc:loc+batch_size]
  else:
    ehr = test_ehr_dataset[loc:loc+batch_size]
    
  batch_ehr = np.zeros((len(ehr), config.n_ctx, config.total_vocab_size))
  batch_mask = np.zeros((len(ehr), config.n_ctx, 1))
  for i, p in enumerate(ehr):
    visits = p['visits']
    for j, v in enumerate(visits):
      batch_ehr[i,j+2][v] = 1
      batch_mask[i,j+2] = 1
    batch_ehr[i,1,config.code_vocab_size:config.code_vocab_size+config.label_vocab_size] = np.array(p['labels']) # Set the patient labels
    batch_ehr[i,len(visits)+1,config.code_vocab_size+config.label_vocab_size+1] = 1 # Set the final visit to have the [END] token
    batch_ehr[i,len(visits)+2:,config.code_vocab_size+config.label_vocab_size+2] = 1 # Set the rest to the [PAD] visit token
  
  batch_mask[:,1] = 1 # Set the mask to cover the labels
  batch_ehr[:,0,config.code_vocab_size+config.label_vocab_size] = 1 # Set the first visits to be the [START] token
  batch_mask = batch_mask[:,1:,:] # Shift the mask to match the shifted labels and predictions the model will return
  return batch_ehr, batch_mask

def conf_mat(x, y):
  """ Return confusion matrix [[TN, FP], [FN, TP]]."""
  totaltrue = np.sum(x)
  totalfalse = len(x) - totaltrue
  truepos, totalpos = np.sum(x & y), np.sum(y)
  falsepos = totalpos - truepos
  return np.array([[totalfalse - falsepos, falsepos], #true negatives, false positives
                   [totaltrue - truepos, truepos]]) #false negatives, true positives

# ========== LOAD BEST MODEL CHECKPOINT ==========
model = HALOModel(config).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

checkpoint = torch.load('./save/halo_model', map_location=torch.device(device))  # matches the name train_model.py saves
model.load_state_dict(checkpoint['model'])
optimizer.load_state_dict(checkpoint['optimizer'])

# ========== TEST SET EVALUATION ==========
confusion_matrix = None
probability_list = []
loss_list = []
n_visits = 0
n_pos_codes = 0
n_total_codes = 0
model.eval()
with torch.no_grad():
 for v_i in tqdm(range(0, len(test_ehr_dataset), 2*config.batch_size)):
   # Get batch inputs
   batch_ehr, batch_mask = get_batch(v_i, 2*config.batch_size, 'test')
   batch_ehr = torch.tensor(batch_ehr, dtype=torch.float32).to(device)
   batch_mask = torch.tensor(batch_mask, dtype=torch.float32).to(device)
    
   # Get batch outputs
   test_loss, predictions, labels = model(batch_ehr, position_ids=None, ehr_labels=batch_ehr, ehr_masks=batch_mask, pos_loss_weight=config.pos_loss_weight)
   batch_mask_array = batch_mask.squeeze().cpu().detach().numpy()
   # excluded padded positions from confusion matrix counts
   rounded_preds = np.around(predictions.squeeze().cpu().detach().numpy()).transpose((2,0,1)) 
   rounded_preds = rounded_preds + batch_mask_array - 1 # Setting the masked visits to be -1 to be ignored by the confusion matrix
   rounded_preds = rounded_preds.flatten()
   true_values = labels.squeeze().cpu().detach().numpy().transpose((2,0,1))
   true_values = true_values + batch_mask_array - 1 # Setting the masked visits to be -1 to be ignored by the confusion matrix
   true_values = true_values.flatten()

   # Append test lost
   loss_list.append(test_loss.cpu().detach().numpy())
    
   # Add number of visits and codes
   n_visits += torch.sum(batch_mask).cpu().item()
   n_pos_codes += torch.sum(labels).cpu().item()
   n_total_codes += (torch.sum(batch_mask) * config.total_vocab_size).cpu().item()

   # Add confusion matrix
   batch_cmatrix = conf_mat(true_values == 1, rounded_preds == 1)
   batch_cmatrix[0][0] = torch.sum(batch_mask) * config.total_vocab_size - batch_cmatrix[0][1] - batch_cmatrix[1][0] - batch_cmatrix[1][1] # Remove the masked values
   confusion_matrix = batch_cmatrix if confusion_matrix is None else confusion_matrix + batch_cmatrix

   # Calculate and add probabilities 
   # Note that the masked codes will have probability 1 and be ignored
   label_probs = torch.abs(labels - 1.0 + predictions)
   log_prob = torch.sum(torch.log(label_probs)).cpu().item()
   probability_list.append(log_prob)

# Save intermediate values in case the generation fails 
intermediate = {}
intermediate["Losses"] = loss_list
intermediate["Confusion Matrix"] = confusion_matrix
intermediate["Probabilities"] = probability_list
intermediate["Num Visits"] = n_visits
intermediate["Num Positive Codes"] = n_pos_codes
intermediate["Num Total Codes"] = n_total_codes
pickle.dump(intermediate, open("./results/testing_stats/HALO_intermediate_results.pkl", "wb"))

# Extract, save, and print final test metrics
avg_loss = np.nanmean(loss_list)
tn, fp, fn, tp = confusion_matrix.ravel()
acc = (tn + tp)/(tn+fp+fn+tp)
prc = tp/(tp+fp)
rec = tp/(tp+fn)
f1 = (2 * prc * rec)/(prc + rec)
log_probability = np.sum(probability_list)
pp_visit = np.exp(-log_probability/n_visits)
pp_positive = np.exp(-log_probability/n_pos_codes)
pp_possible = np.exp(-log_probability/n_total_codes)

metrics_dict = {}
metrics_dict['Test Loss'] = avg_loss
metrics_dict['Confusion Matrix'] = confusion_matrix
metrics_dict['Accuracy'] = acc
metrics_dict['Precision'] = prc
metrics_dict['Recall'] = rec
metrics_dict['F1 Score'] = f1
metrics_dict['Test Log Probability'] = log_probability
metrics_dict['Perplexity Per Visit'] = pp_visit
metrics_dict['Perplexity Per Positive Code'] = pp_positive
metrics_dict['Perplexity Per Possible Code'] = pp_possible
pickle.dump(metrics_dict, open("./results/testing_stats/HALO_Metrics.pkl", "wb"))

print("Average Test Loss: ", avg_loss)
print("Confusion Matrix: ", confusion_matrix)
print('Accuracy: ', acc)
print('Precision: ', prc)
print('Recall: ', rec)
print('F1 Score: ', f1)
print('Test Log Probability: ', log_probability)
print('Perplexity Per Visit: ', pp_visit)
print('Perplexity Per Positive Code: ', pp_positive)
print('Perplexity Per Possible Code: ', pp_possible)

# ========== SYNTHETIC DATA GENERATION ==========
def sample_sequence(model, length, context, batch_size, device='cuda', sample=True):
  """ Autoregressively generate a batch of sequences starting from [START] token."""
  empty = torch.zeros((1,1,config.total_vocab_size), device=device, dtype=torch.float32).repeat(batch_size, 1, 1)
  context = torch.tensor(context, device=device, dtype=torch.float32).unsqueeze(0).repeat(batch_size, 1)
  prev = context.unsqueeze(1)
  context = None
  with torch.no_grad():
    for _ in range(length-1):
      prev = model.sample(torch.cat((prev,empty), dim=1), sample)
      if torch.sum(torch.sum(prev[:,:,config.code_vocab_size+config.label_vocab_size+1], dim=1).bool().int(), dim=0).item() == batch_size:
        break
  ehr = prev.cpu().detach().numpy()
  prev = None
  empty = None
  return ehr

def convert_ehr(ehrs, index_to_code=None):
  """Convert generated tensor array back into {'visits': [...], 'labels': [...]} dictionaries."""
  ehr_outputs = []
  for i in range(len(ehrs)):
    ehr = ehrs[i]
    ehr_output = []
    labels_output = ehr[1][config.code_vocab_size:config.code_vocab_size+config.label_vocab_size]
    if index_to_code is not None:
      labels_output = [index_to_code[idx + config.code_vocab_size] for idx in np.nonzero(labels_output)[0]]
    for j in range(2, len(ehr)):
      visit = ehr[j]
      visit_output = []
      indices = np.nonzero(visit)[0]
      end = False
      for idx in indices:
        if idx < config.code_vocab_size: 
          visit_output.append(index_to_code[idx] if index_to_code is not None else idx)
        elif idx == config.code_vocab_size+config.label_vocab_size+1:
          end = True
      if visit_output != []:
        ehr_output.append(visit_output)
      if end:
        break
    ehr_outputs.append({'visits': ehr_output, 'labels': labels_output})
  ehr = None
  ehr_output = None
  labels_output = None
  visit = None
  visit_output = None
  indices = None
  return ehr_outputs

# Generate Synthetic EHR dataset
synthetic_ehr_dataset = []
stoken = np.zeros(config.total_vocab_size)
stoken[config.code_vocab_size+config.label_vocab_size] = 1
for i in tqdm(range(0, len(train_ehr_dataset), config.sample_batch_size)):
  bs = min([len(train_ehr_dataset)-i, config.sample_batch_size])
  batch_synthetic_ehrs = sample_sequence(model, config.n_ctx, stoken, batch_size=bs, device=device, sample=True)
  batch_synthetic_ehrs = convert_ehr(batch_synthetic_ehrs)
  synthetic_ehr_dataset += batch_synthetic_ehrs

pickle.dump(synthetic_ehr_dataset, open(f'./results/datasets/haloDataset.pkl', 'wb'))

# Save a readable tag-name version and a 50-record text preview
readable_dataset = [{'labels': [id_to_label[l] for l in np.nonzero(np.array(p['labels']))[0]],
                     'visits': [[index_to_code[c] for c in v] for v in p['visits']]}
                    for p in synthetic_ehr_dataset]
pickle.dump(readable_dataset, open('./results/datasets/haloDataset_readable.pkl', 'wb'))
with open('./results/datasets/haloDataset_readable_sample.txt', 'w') as f:
  for i, p in enumerate(readable_dataset[:50]):
    f.write(f"=== Synthetic record {i} | labels: {p['labels']}\n")
    for j, v in enumerate(p['visits']):
      f.write(f"  day {j+1}: {', '.join(v)}\n")
print(f"Saved {len(synthetic_ehr_dataset)} synthetic records to ./results/datasets/")
