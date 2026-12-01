ECGR 3120 – Magnetically Steered Cardiac Ablation
Geovany Linares

This Python project simulates how a magnetic field steers a catheter tip
and how contact with the heart wall affects power deposited in the tissue.

How to run on Windows with Python 3.12

Download and extract the repository. Open Command Prompt in the folder
that contains run_project.py. Run these commands one at a time:

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_project.py

The program runs the 29 course tests and generates the project results.
The graphs are saved in figures/ and the numerical results in results/.
