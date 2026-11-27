Lab 1: SVM Classification of the NSL-KDD Dataset
Student: Abdulkhaliq Abdulrahman Ramadan  |  ID: TCM 900  |  Group: B
Course: Introduction to Artificial Intelligence, Northern Technical University

CONTENTS
  report/Lab1_Report_TCM900.pdf   the lab report
  code/lab1_svm_nslkdd.ipynb      the notebook (all tasks + bonus), run top to bottom
  code/lab1_svm_nslkdd.py         the same code as a plain Python script
  code/requirements.txt           library versions
  code/pipeline_flowchart.dot     Graphviz source of Figure 2 (pipeline flowchart)
  results/                        all tables (.csv) and figures (.png) produced by the code

WHERE TO PUT THE DATASET (not included in this ZIP)
  Download NSL-KDD from https://www.unb.ca/cic/datasets/nsl.html and copy these two files
  into a folder named "data" next to the "code" folder:

    Lab1_TCM900_AbdulkhaliqAbdulrahmanRamadan/
    ├── data/
    │   ├── KDDTrain+.txt
    │   └── KDDTest+.txt
    ├── code/
    └── results/

  The code reads ../data relative to the code folder. A different folder can be given with
  the environment variable NSLKDD_DIR (for example: set NSLKDD_DIR=C:\datasets\NSL-KDD).

HOW TO RUN
  1. Install Python 3.11 or newer.
  2. Open a terminal in the "code" folder and install the libraries:
         pip install -r requirements.txt
  3. Run the notebook from top to bottom:
         jupyter notebook lab1_svm_nslkdd.ipynb      (then Kernel > Restart & Run All)
     or run the script:
         python lab1_svm_nslkdd.py
  4. All results are written to ../results. The full run (including the grid search, the
     full-training-set check and the bonus task) took about 30 minutes on the student's laptop (Windows 11, Intel Core i5-1135G7, 12 GB RAM).

NOTES
  * random_state=42 is used everywhere, so all metrics are reproducible. Training and
    prediction times depend on the computer and will differ slightly between runs.
  * Figure 2 (pipeline_flowchart.png) was drawn with Graphviz:
         dot -Tpng -Gdpi=200 pipeline_flowchart.dot -o ../results/pipeline_flowchart.png
