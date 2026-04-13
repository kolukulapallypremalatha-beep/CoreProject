GROUP-3 
KAUSHIK BUDIDA
PREMA LATHA KOLUKULAPALLY


Evaluating Hand Gesture Interfaces

Basic Requirements to Run Python Files:

->Python 3.7 or above

->A functioning webcam

->pip(Windows) or pip3(Mac/Linux) installed

->Scripts and gesture_log.csv should be in the same folder


Required pip Installation:

For Windows:
->open Command Prompt and run : pip install opencv-python mediapipe pandas matplotlib seaborn scipy

For Mac/Linux:
->Open Terminal and run: pip3 install opencv-python mediapipe pandas matplotlib seaborn scipy


FILE: HCI_FinalProject.py

Required Dependencies:
-opencv-python
-mediapipe
-pandas
-time
-os

Purpose:
->Uses a webcam to recognize static hand gestures (A, B, C, D)
->Records the user, gesture, start time, and end time into a CSV

Output:
->Creates or appends to gesture_log.csv with the following columns: user, gesture, start_time, end_time

How to Run:
->Windows - python HCI_FinalProject.py
->Mac/Linux - python3 HCI_FinalProject.py


FILE: Data_Analysis_plot.py

Required Dependencies:
-pandas
-matplotlib
-seaborn
-numpy
-re

Purpose:
->Reads gesture_log.csv and plots the average time per gesture for each user.

Output:
->Displays a bar chart using Seaborn showing:
	-X-axis: Gestures
	-Y-axis: Average duration (seconds)
	-Color-coded by user
	
How to Run:
->Windows - python Data_Analysis_plot.py
->Mac/Linux - python3 Data_Analysis_plot.py


FILE: Data_Analysis_t-test.py

Required Dependencies:
-pandas
-matplotlib
-scipy
-itertools

Purpose:
->Performs pairwise t-tests on gesture durations to find significant differences

Output:
->Console output of T-test statistics
->Bar chart of p-values:
	-Red bars indicate statistically significant results (p < 0.05)

How to Run:
->Windows - python Data_Analysis_t-test.py
->Mac/Linux - python3 Data_Analysis_t-test.py
	