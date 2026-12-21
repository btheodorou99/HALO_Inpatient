# CSI4900 HALO Synthetic Insider Risk Generation

Winona Chung

Shiraz Atamna

## Steps (Testing / Running On Your Personal Computer)

1. Clone this forked repository.
   
2. Start up your virtual environment. We are using [venv](https://docs.python.org/3/library/venv.html).

    *Note: This is optional, skip to the next step if you do not wish to use a virtual environment.*

   In your terminal, type:

   ```python -m venv venv```

   Activate the venv using:

   ```venv\Scripts\activate``` (Windows)

   ```source venv/bin/activate``` (Mac / Linux)
  
3. Install the dependencies. In your terminal, type:

   ```pip install -r requirements.txt```

   Your virtual environment/computer now has the required dependencies.

4. Download CERT r4.2 dataset (r4.2.tar.bz2, ~4.49 GB) and the insider answers (answers.tar.bz2, ~1.2MB) from [KiltHub](https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247).

   Place the files in the main folder of the repository. You are now prepared to start running code.

   *You do not need to unzip either file.*

5. Generating the Dataset

   Run ```build_insider_dataset.py```. This will build the dataset and will leave its results in a new folder ```data/insider/```.

6. Setting ```config.py```

   ```config.py``` has settings for a test run that can be done on your personal computer and the full 50 epoch settings (that should be done on a computer cluster).

   **Its default is the compute cluster settings. For personal computer use, make sure to comment out the compute cluster settings and un-comment the "Test Settings For Computer" code in ```config.py```!**

7. Training a Model

   Run ```train_model.py```. This trains the model and places it inside a new folder ```save/```.

8. Testing a Model

   Run ```test_model.py```.

9. Evaluation

   You can run some evaluations by running ```evaluate_insider.py``` and ```check_synthetic.py```.

## Running On A Compute Cluster

You can follow the instructions above generally to run on a cluster. You will need to install the same dependencies.

*I suggest running the dataset generation code (```build_insider_dataset.py```) on your personal computer, then transferring the resulting dataset files to the cluster instead of bringing r4.2.tar.bz2 itself.*

For training, testing and evaluating, there are ```.slurm``` files (```train.slurm```, ```test.slurm```, ```evaluate.slurm``` respectively) in ```cluster/```.

## Other Notes

Make sure to match the settings in ```config.py``` to the vocabulary sizes ```build_insider_dataset.py``` print.

Before retraining a rebuilt dataset, make sure to delete the ```save/halo_model```. (Otherwise training can silently resume from the old model.)

## Original Files
- Original HALO files were not removed from the repository. Instead they were moved to ```continuous_variables/``` and ```original_halo/```. For this project, they do not need to be used/looked at.

- Below is the orignal README.md content.

---

# HALO
[![DOI](https://zenodo.org/badge/627704812.svg)](https://zenodo.org/badge/latestdoi/627704812)

This is the source code for reproducing the inpatient dataset experiments found in the paper "Synthesizing Extremely High Dimensional Electronic Health Records."

## Generating the Dataset
This code interfaces with the pubilc MIMIC-III ICU stay database. Before using the code, you will need to apply, complete training, and download the ADMISSIONS and DIAGNOSES_ICD tables from <https://physionet.org>. From there, generate an empty directory `data/`, edit the `mimic_dir` variable in the file `build_dataset.py`, and run that file. It will generate all of the relevant data files.

## Training a Model
Next, a model can be training by creating an empt `save/` directory and running the `train_model.py` script.

## Training Baseline Models
Next, any desired baseline models may be trained by changing your working directory to `baselines/{baseline_model}` and running the corresponding `train_{baseline_model}.py` script

## Evaluating the Model(s)
Finally, the trained model and its synthetic data may be evaluated. Before beginning, create the following directory paths:
* `results/datasets`
* `results/dataset_stats/plots`
* `results/testing_stats`
* `results/synthetic_training_stats`
* `results/privacy_evaluations`

After these directories are created, first run the `test_model.py` script (along with any corresponding `test_{baseline_model}.py` in the directories from the previous section). This will generate perplexity, prediction, and synthetic dataset results. From there, you may run any other evaluation scripts (prefixed with evaluate_), making sure any references to unrun baseline models are commented out. All corresponding results will be printed and saved to pickle files.
