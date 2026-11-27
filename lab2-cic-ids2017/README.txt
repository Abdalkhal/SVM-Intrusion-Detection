Lab 2: SVM Classification of the CIC-IDS2017 Dataset
Student: Abdulkhaliq Abdulrahman Ramadan  |  ID: TCM 900  |  Group: B
Course: Introduction to Artificial Intelligence, Northern Technical University

CONTENTS
  report/Lab2_Report_TCM900.pdf     the lab report
  code/lab2_svm_cicids2017.py       the full code (all tasks + bonus), run from top to bottom
  code/lab2_svm_cicids2017.ipynb    the same code as a Jupyter notebook
  code/requirements.txt             library versions
  code/pipeline_flowchart.dot       Graphviz source of Figure 2 (pipeline flowchart)
  results/                          all tables (.csv), figures (.png), selected_features.txt, run_info.json

WHERE TO PUT THE DATASET (not included in this ZIP)
  Download MachineLearningCSV.zip (CIC-IDS2017) from
  https://www.unb.ca/cic/datasets/ids-2017.html  ->  http://cicresearch.ca/CICDataset/CIC-IDS-2017/
  Unzip it and put the 8 CSV files (or the whole "MachineLearningCVE" folder) into a folder named "data"
  next to the "code" folder:

    Lab2_TCM900_AbdulkhaliqAbdulrahmanRamadan/
    ├── data/
    │   ├── Monday-WorkingHours.pcap_ISCX.csv
    │   ├── Tuesday-WorkingHours.pcap_ISCX.csv
    │   ├── ... (8 CSV files in total)
    ├── code/
    └── results/

  The code reads ../data relative to the code folder. Another folder can be given with the
  environment variable CICIDS_DIR (for example: set CICIDS_DIR=C:\datasets\MachineLearningCVE).

HOW TO RUN
  1. Install Python 3.11 or newer.
  2. Open a terminal in the "code" folder and install the libraries:
         pip install -r requirements.txt
  3. Run the script (recommended):
         python lab2_svm_cicids2017.py
     or open the notebook and use Kernel > Restart Kernel and Run All Cells.
  4. All results are written to ../results.

NOTES
  * Loading and cleaning 2.8 million flows needs about 4.5 GB of free RAM.
  * random_state=42 is used everywhere, so all metrics are reproducible. Times depend on the computer.
  * The full run (cleaning, grid searches, feature-selection comparison, bonus) took about 45 minutes
    on the student's laptop (Windows 11, Intel Core i5-1135G7, 12 GB RAM).
